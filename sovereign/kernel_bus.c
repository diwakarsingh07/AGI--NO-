#include "bus.h"
#include "mmap_loader.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float silu(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return 0.0f;
    return x / (1.0f + expf(-x));
}

static float sigmoidf_safe(float x) {
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

static float l2_norm(const float* v, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        s += (double)v[i] * (double)v[i];
    }
    return (float)sqrt(s);
}

static int has_nonfinite(const float* v, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        if (!isfinite(v[i])) return 1;
    }
    return 0;
}

static void rms_norm(const float* in, float* out, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        s += (double)in[i] * (double)in[i];
    }
    float inv = 1.0f / sqrtf((float)(s / (double)n) + 1e-6f);
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = in[i] * inv;
    }
}

static void clamp_bus_norm(float* bus, uint32_t n, float min_n, float max_n) {
    float nm = l2_norm(bus, n);
    if (!isfinite(nm) || nm < 1e-6f) {
        return;
    }
    float target = nm;
    if (nm > max_n) target = max_n;
    else if (nm < min_n) target = min_n;
    if (target != nm) {
        float g = target / nm;
        for (uint32_t i = 0; i < n; ++i) bus[i] *= g;
    }
}

/* Forward pass: residual int8 MLP adapter + optional LoRA delta + halt neuron. */
static float run_module_step(const MappedModule* m, LatentPacket* pkt, float* h_buf, float* xnorm, float* delta) {
    const uint32_t in_d = m->hdr->in_dim;
    const uint32_t out_d = m->hdr->out_dim;
    const uint32_t hid_d = m->hdr->hidden_dim;
    const float rscale = m->hdr->residual_scale;

    rms_norm(pkt->bus, xnorm, in_d);

    for (uint32_t j = 0; j < hid_d; ++j) {
        const int8_t* row = m->w1 + (size_t)j * (size_t)in_d;
        float acc = 0.0f;
        for (uint32_t i = 0; i < in_d; ++i) {
            acc += (float)row[i] * xnorm[i];
        }
        h_buf[j] = silu(acc * m->s1[j] + m->b1[j]);
    }

    for (uint32_t o = 0; o < out_d; ++o) {
        const int8_t* row = m->w2 + (size_t)o * (size_t)hid_d;
        float acc = 0.0f;
        for (uint32_t j = 0; j < hid_d; ++j) {
            acc += (float)row[j] * h_buf[j];
        }
        delta[o] = acc * m->s2[o] + m->b2[o];
    }

    /* Optional Phase 3 LoRA adapter delta: lora_scale * B @ (A @ xnorm) */
    if (m->lora_a && m->lora_b && m->hdr->lora_rank > 0) {
        uint8_t r = m->hdr->lora_rank;
        float low[64];
        if (r <= 64) {
            for (uint8_t k = 0; k < r; ++k) {
                const float* arow = m->lora_a + (size_t)k * (size_t)in_d;
                float acc = 0.0f;
                for (uint32_t i = 0; i < in_d; ++i) acc += arow[i] * xnorm[i];
                low[k] = acc;
            }
            for (uint32_t o = 0; o < out_d; ++o) {
                const float* brow = m->lora_b + (size_t)o * (size_t)r;
                float acc = 0.0f;
                for (uint8_t k = 0; k < r; ++k) acc += brow[k] * low[k];
                delta[o] += m->lora_scale * acc;
            }
            pkt->flags |= SOV_FLAG_LORA;
        }
    }

    for (uint32_t o = 0; o < out_d; ++o) {
        pkt->bus[o] += rscale * delta[o];
    }
    clamp_bus_norm(pkt->bus, out_d, 0.5f, 2.0f);

    float hlogit = m->hdr->halt_bias;
    for (uint32_t o = 0; o < out_d; ++o) {
        hlogit += m->halt_w[o] * pkt->bus[o];
    }
    pkt->confidence = sigmoidf_safe(hlogit);
    pkt->active_mod_id = m->hdr->mod_id;
    return pkt->confidence;
}

/* Compute cosine relevance between projected bus vector and module signature. */
static float score_module_router(const MappedRouter* r, const float* bus, const MappedModule* m) {
    double qnorm = 0.0, snorm = 0.0, dot = 0.0;
    for (uint32_t j = 0; j < SOV_SIG_DIM; ++j) {
        const float* row = r->proj_w + (size_t)j * (size_t)SOV_BUS_DIM;
        float acc = r->proj_b[j];
        for (uint32_t i = 0; i < SOV_BUS_DIM; ++i) acc += row[i] * bus[i];
        qnorm += (double)acc * (double)acc;
        float sv = m->hdr->signature[j];
        snorm += (double)sv * (double)sv;
        dot += (double)acc * (double)sv;
    }
    if (qnorm < 1e-9 || snorm < 1e-9) return 0.0f;
    return (float)(dot / (sqrt(qnorm) * sqrt(snorm)));
}

static int read_f32_file(const char* path, float* out, uint32_t n) {
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    size_t got = fread(out, sizeof(float), n, f);
    fclose(f);
    return (got == n) ? 0 : -2;
}

static int write_f32_file(const char* path, const float* buf, uint32_t n) {
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    size_t put = fwrite(buf, sizeof(float), n, f);
    fclose(f);
    return (put == n) ? 0 : -2;
}

static int cmd_info(const char* path) {
    MappedModule m;
    char err[256];
    if (sovereign_load_module(path, &m, err, sizeof(err)) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    printf(
        "{\"name\":\"%s\",\"mod_id\":%u,\"domain_id\":%u,\"in_dim\":%u,\"out_dim\":%u,"
        "\"hidden_dim\":%u,\"has_lora\":%u,\"lora_rank\":%u,\"file_bytes\":%zu,"
        "\"bus_contract_hash\":%llu,\"map_ms\":%.4f}\n",
        m.hdr->name, m.hdr->mod_id, (unsigned)m.hdr->domain_id,
        m.hdr->in_dim, m.hdr->out_dim, m.hdr->hidden_dim,
        (unsigned)m.hdr->has_lora, (unsigned)m.hdr->lora_rank,
        m.file.file_size, (unsigned long long)m.hdr->bus_contract_hash,
        m.file.map_ms
    );
    sovereign_unload_module(&m);
    return 0;
}

static int cmd_bench(int count, char** paths, int hops) {
    if (count <= 0 || count > SOV_MAX_ACTIVE) {
        fprintf(stderr, "Provide 1..%d module paths.\n", SOV_MAX_ACTIVE);
        return 1;
    }
    MappedModule mods[SOV_MAX_ACTIVE];
    uint32_t max_hid = 1;
    double total_map_ms = 0.0;
    char err[256];

    for (int i = 0; i < count; ++i) {
        if (sovereign_load_module(paths[i], &mods[i], err, sizeof(err)) != 0) {
            fprintf(stderr, "%s\n", err);
            for (int j = 0; j < i; ++j) sovereign_unload_module(&mods[j]);
            return 1;
        }
        total_map_ms += mods[i].file.map_ms;
        if (mods[i].hdr->hidden_dim > max_hid) max_hid = mods[i].hdr->hidden_dim;
    }

    float* h_buf = (float*)calloc(max_hid, sizeof(float));
    float* xnorm = (float*)calloc(SOV_BUS_DIM, sizeof(float));
    float* delta = (float*)calloc(SOV_BUS_DIM, sizeof(float));
    LatentPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    for (uint32_t i = 0; i < SOV_BUS_DIM; ++i) {
        pkt.bus[i] = sinf((float)i * 0.17f);
    }
    clamp_bus_norm(pkt.bus, SOV_BUS_DIM, 1.0f, 1.0f);

    float min_norm = 1e9f, max_norm = 0.0f;
    int nonfinite = 0;
    double t0 = sovereign_now_ms();
    for (int hop = 0; hop < hops; ++hop) {
        int idx = hop % count;
        pkt.hop = (uint32_t)hop;
        run_module_step(&mods[idx], &pkt, h_buf, xnorm, delta);
        float nm = l2_norm(pkt.bus, SOV_BUS_DIM);
        if (nm < min_norm) min_norm = nm;
        if (nm > max_norm) max_norm = nm;
        if (has_nonfinite(pkt.bus, SOV_BUS_DIM)) nonfinite++;
    }
    double infer_ms = sovereign_now_ms() - t0;

    printf(
        "{\"modules\":%d,\"hops\":%d,\"total_map_ms\":%.4f,\"avg_map_ms\":%.4f,"
        "\"infer_ms\":%.4f,\"ms_per_hop\":%.4f,\"min_norm\":%.4f,\"max_norm\":%.4f,"
        "\"nonfinite_hops\":%d,\"final_confidence\":%.4f}\n",
        count, hops, total_map_ms, total_map_ms / (double)count,
        infer_ms, infer_ms / (double)hops, min_norm, max_norm, nonfinite, pkt.confidence
    );

    free(h_buf); free(xnorm); free(delta);
    for (int i = 0; i < count; ++i) sovereign_unload_module(&mods[i]);
    return (nonfinite == 0) ? 0 : 2;
}

static int cmd_run(
    const char* in_path,
    const char* out_path,
    const char* router_path,
    int count,
    char** mod_paths,
    int max_hops,
    float tau
) {
    if (count <= 0 || count > SOV_MAX_MODULES) {
        fprintf(stderr, "Invalid module count.\n");
        return 1;
    }
    char err[256];
    LatentPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    if (read_f32_file(in_path, pkt.bus, SOV_BUS_DIM) != 0) {
        fprintf(stderr, "Failed reading input bus: %s\n", in_path);
        return 1;
    }
    clamp_bus_norm(pkt.bus, SOV_BUS_DIM, 0.5f, 2.0f);

    MappedRouter router;
    int has_router = 0;
    double route_ms = 0.0;
    if (router_path && strlen(router_path) > 0) {
        if (sovereign_load_router(router_path, &router, err, sizeof(err)) != 0) {
            fprintf(stderr, "%s\n", err);
            return 1;
        }
        has_router = 1;
        if (tau <= 0.0f) tau = router.hdr->halt_threshold;
    }
    if (tau <= 0.0f) tau = 0.85f;

    /* Map modules once per episode, score with pinned router, keep top-2 pinned. */
    MappedModule loaded[SOV_MAX_MODULES];
    float scores[SOV_MAX_MODULES];
    uint32_t max_hid = 1;
    double t_route = sovereign_now_ms();
    for (int i = 0; i < count; ++i) {
        if (sovereign_load_module(mod_paths[i], &loaded[i], err, sizeof(err)) != 0) {
            fprintf(stderr, "%s\n", err);
            for (int j = 0; j < i; ++j) sovereign_unload_module(&loaded[j]);
            if (has_router) sovereign_unload_router(&router);
            return 1;
        }
        if (has_router && loaded[i].hdr->bus_contract_hash != router.hdr->bus_contract_hash) {
            fprintf(stderr, "Bus contract hash mismatch in %s\n", mod_paths[i]);
            for (int j = 0; j <= i; ++j) sovereign_unload_module(&loaded[j]);
            sovereign_unload_router(&router);
            return 3;
        }
        scores[i] = has_router ? score_module_router(&router, pkt.bus, &loaded[i]) : 1.0f;
        if (loaded[i].hdr->hidden_dim > max_hid) max_hid = loaded[i].hdr->hidden_dim;
    }

    int top1 = 0, top2 = (count > 1 ? 1 : 0);
    if (count > 1 && scores[1] > scores[0]) { top1 = 1; top2 = 0; }
    for (int i = 2; i < count; ++i) {
        if (scores[i] > scores[top1]) { top2 = top1; top1 = i; }
        else if (scores[i] > scores[top2]) { top2 = i; }
    }
    route_ms = sovereign_now_ms() - t_route;

    float* h_buf = (float*)calloc(max_hid, sizeof(float));
    float* xnorm = (float*)calloc(SOV_BUS_DIM, sizeof(float));
    float* delta = (float*)calloc(SOV_BUS_DIM, sizeof(float));

    double t_inf = sovereign_now_ms();
    int hops_done = 0;
    const char* halt_reason = "max_hops";
    float final_delta = 0.0f;
    float* prev_bus = (float*)calloc(SOV_BUS_DIM, sizeof(float));

    /* CARA Upgrade 1: Shannon entropy over router softmax -> sys1_fast vs sys2_slow */
    float max_sc = scores[0];
    for (int i = 1; i < count; ++i) if (scores[i] > max_sc) max_sc = scores[i];
    double sum_e = 0.0;
    for (int i = 0; i < count; ++i) sum_e += exp((double)(scores[i] - max_sc) * 4.0);
    double ent = 0.0;
    for (int i = 0; i < count; ++i) {
        double p = exp((double)(scores[i] - max_sc) * 4.0) / sum_e;
        if (p > 1e-12) ent -= p * log(p);
    }
    double norm_ent = (count > 1) ? (ent / log((double)count)) : 0.0;
    const char* mode = (norm_ent > 0.55) ? "sys2_slow" : "sys1_fast";
    int eff_hops = (norm_ent > 0.55 || max_hops < 2) ? max_hops : (max_hops < 3 ? max_hops : 3);

    for (int hop = 0; hop < eff_hops; ++hop) {
        memcpy(prev_bus, pkt.bus, sizeof(float) * SOV_BUS_DIM);
        int chosen = (hop % 2 == 0 || count == 1 || norm_ent <= 0.55) ? top1 : top2;
        pkt.hop = (uint32_t)hop;
        float conf = run_module_step(&loaded[chosen], &pkt, h_buf, xnorm, delta);
        double dsq = 0.0;
        for (uint32_t k = 0; k < SOV_BUS_DIM; ++k) {
            double df = (double)pkt.bus[k] - (double)prev_bus[k];
            dsq += df * df;
        }
        final_delta = (float)sqrt(dsq);
        hops_done = hop + 1;
        if (conf >= tau) {
            pkt.flags |= SOV_FLAG_HALTED;
            halt_reason = "confidence";
            break;
        }
        /* CARA Upgrade 2: Banach fixed-point convergence check */
        if (hop > 0 && final_delta < 1e-3f) {
            pkt.flags |= SOV_FLAG_HALTED;
            halt_reason = "fixed_point";
            break;
        }
    }
    double infer_ms = sovereign_now_ms() - t_inf;

    int wrc = write_f32_file(out_path, pkt.bus, SOV_BUS_DIM);
    if (wrc != 0) {
        fprintf(stderr, "Failed writing output bus: %s\n", out_path);
    }

    printf(
        "{\"top1\":\"%s\",\"top1_score\":%.4f,\"top2\":\"%s\",\"top2_score\":%.4f,"
        "\"mode\":\"%s\",\"norm_entropy\":%.4f,\"halt_reason\":\"%s\",\"final_delta\":%.6f,"
        "\"hops\":%d,\"halted\":%s,\"confidence\":%.4f,\"final_norm\":%.4f,"
        "\"lora_used\":%s,\"route_ms\":%.4f,\"infer_ms\":%.4f}\n",
        loaded[top1].hdr->name, scores[top1],
        loaded[top2].hdr->name, scores[top2],
        mode, norm_ent, halt_reason, final_delta,
        hops_done, (pkt.flags & SOV_FLAG_HALTED) ? "true" : "false",
        pkt.confidence, l2_norm(pkt.bus, SOV_BUS_DIM),
        (pkt.flags & SOV_FLAG_LORA) ? "true" : "false",
        route_ms, infer_ms
    );

    free(prev_bus); free(h_buf); free(xnorm); free(delta);
    for (int i = 0; i < count; ++i) sovereign_unload_module(&loaded[i]);
    if (has_router) sovereign_unload_router(&router);
    return (wrc == 0) ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage:\n"
                        "  %s --info <mod.bin>\n"
                        "  %s --bench <hops> <mod1.bin> [mod2.bin ...]\n"
                        "  %s --run <in.f32> <out.f32> <router.bin|-> <max_hops> <tau> <mod1.bin> [mod2.bin ...]\n",
                argv[0], argv[0], argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "--info") == 0) {
        return cmd_info(argv[2]);
    }
    if (strcmp(argv[1], "--bench") == 0 && argc >= 4) {
        int hops = atoi(argv[2]);
        if (hops < 1) hops = 20;
        return cmd_bench(argc - 3, argv + 3, hops);
    }
    if (strcmp(argv[1], "--run") == 0 && argc >= 8) {
        const char* rpath = (strcmp(argv[4], "-") == 0) ? NULL : argv[4];
        int max_hops = atoi(argv[5]);
        float tau = (float)atof(argv[6]);
        if (max_hops < 1) max_hops = 12;
        return cmd_run(argv[2], argv[3], rpath, argc - 7, argv + 7, max_hops, tau);
    }
    fprintf(stderr, "Unknown arguments.\n");
    return 1;
}
