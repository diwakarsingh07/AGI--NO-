/* Image 1 Laptop Micro-Testbed: In-memory C array loop for 10,000 x 200-param int8 models.
 *
 * Binary layout (micro_swarm_10k.bin):
 *   Header (64 bytes):
 *     uint32_t magic       = 0x4D53574DU ("MSWM")
 *     uint32_t version     = 1
 *     uint32_t num_units   = 10000
 *     uint32_t params_unit = 200  (W1[9,16]=144, B1[9]=9, W2[3,9]=27, B2[3]=3, pad=17)
 *     uint32_t in_dim      = 16
 *     uint32_t num_buckets = K
 *     uint32_t pad[10]
 *   Data:
 *     int8_t   weights[num_units * 200]      (~2.0 MB contiguous, L3 cache friendly!)
 *     float    scales[num_units]
 *     float    sigs[num_units * 16]
 *     float    centroids[num_buckets * 16]
 *     int32_t  offsets[num_buckets + 1]
 *     int32_t  flat_ids[num_units]
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  static double now_ms(void) {
      static LARGE_INTEGER freq = {0};
      LARGE_INTEGER c;
      if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
      QueryPerformanceCounter(&c);
      return (double)c.QuadPart * 1000.0 / (double)freq.QuadPart;
  }
#else
  #include <time.h>
  static double now_ms(void) {
      struct timespec ts;
      clock_gettime(CLOCK_MONOTONIC, &ts);
      return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
  }
#endif

#define MSWM_MAGIC   0x4D53574DU
#define MSWM_VERSION 1U
#define IN_DIM       16U
#define HID_DIM      9U
#define OUT_DIM      3U
#define UNIT_BYTES   200U

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t num_units;
    uint32_t params_unit;
    uint32_t in_dim;
    uint32_t num_buckets;
    uint32_t pad[10];
} SwarmHeader;

static void unit_forward(const int8_t* wq, float scale, const float* x, float* out3) {
    float h[HID_DIM];
    /* W1[9, 16] at offset 0, B1[9] at offset 144 */
    for (uint32_t j = 0; j < HID_DIM; ++j) {
        const int8_t* row = wq + j * IN_DIM;
        float acc = (float)wq[144 + j];
        for (uint32_t i = 0; i < IN_DIM; ++i) acc += (float)row[i] * x[i];
        h[j] = tanhf(acc * scale);
    }
    /* W2[3, 9] at offset 153, B2[3] at offset 180 */
    for (uint32_t o = 0; o < OUT_DIM; ++o) {
        const int8_t* row = wq + 153 + o * HID_DIM;
        float acc = (float)wq[180 + o] * scale;
        for (uint32_t j = 0; j < HID_DIM; ++j) acc += ((float)row[j] * scale) * h[j];
        out3[o] = acc;
    }
}

static float dot16(const float* a, const float* b) {
    float s = 0.0f;
    for (uint32_t i = 0; i < IN_DIM; ++i) s += a[i] * b[i];
    return s;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <micro_swarm_10k.bin> [queries=1000] [probe_buckets=4]\n", argv[0]);
        return 1;
    }
    const char* path = argv[1];
    int n_queries = (argc >= 3) ? atoi(argv[2]) : 1000;
    int probe_b = (argc >= 4) ? atoi(argv[3]) : 4;
    if (n_queries < 1) n_queries = 1000;
    if (probe_b < 1) probe_b = 4;

    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Cannot open %s\n", path);
        return 1;
    }
    SwarmHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != MSWM_MAGIC || hdr.version != MSWM_VERSION ||
        hdr.params_unit != UNIT_BYTES || hdr.in_dim != IN_DIM) {
        fprintf(stderr, "Invalid swarm header in %s\n", path);
        fclose(f);
        return 2;
    }
    if ((uint32_t)probe_b > hdr.num_buckets) probe_b = (int)hdr.num_buckets;

    const uint32_t N = hdr.num_units;
    const uint32_t K = hdr.num_buckets;

    int8_t*   weights   = (int8_t*)malloc((size_t)N * UNIT_BYTES);
    float*    scales    = (float*)malloc((size_t)N * sizeof(float));
    float*    sigs      = (float*)malloc((size_t)N * IN_DIM * sizeof(float));
    float*    centroids = (float*)malloc((size_t)K * IN_DIM * sizeof(float));
    int32_t*  offsets   = (int32_t*)malloc((size_t)(K + 1) * sizeof(int32_t));
    int32_t*  flat_ids  = (int32_t*)malloc((size_t)N * sizeof(int32_t));

    if (!weights || !scales || !sigs || !centroids || !offsets || !flat_ids) {
        fprintf(stderr, "Out of memory\n");
        fclose(f);
        return 3;
    }

    size_t ok = 1;
    ok &= (fread(weights, UNIT_BYTES, N, f) == N);
    ok &= (fread(scales, sizeof(float), N, f) == N);
    ok &= (fread(sigs, sizeof(float) * IN_DIM, N, f) == N);
    ok &= (fread(centroids, sizeof(float) * IN_DIM, K, f) == K);
    ok &= (fread(offsets, sizeof(int32_t), K + 1, f) == K + 1);
    ok &= (fread(flat_ids, sizeof(int32_t), N, f) == N);
    fclose(f);
    if (!ok) {
        fprintf(stderr, "Truncated swarm binary %s\n", path);
        return 4;
    }

    int* top_b = (int*)malloc((size_t)probe_b * sizeof(int));
    float* b_sc = (float*)malloc((size_t)probe_b * sizeof(float));
    int nonfinite = 0;
    uint64_t total_scanned = 0;
    float accum_sum = 0.0f;

    double t0 = now_ms();
    for (int q = 0; q < n_queries; ++q) {
        float x[IN_DIM] = {0};
        uint32_t fam = (uint32_t)(q % 4);
        for (uint32_t i = 0; i < 4; ++i) {
            x[fam * 4 + i] = 0.6f + 0.1f * (float)((q + (int)i) % 5);
        }
        float xnorm = sqrtf(dot16(x, x));
        if (xnorm > 1e-6f) {
            for (uint32_t i = 0; i < IN_DIM; ++i) x[i] /= xnorm;
        }

        /* Level 1: Find top probe_b coarse buckets */
        for (int p = 0; p < probe_b; ++p) { top_b[p] = 0; b_sc[p] = -1e9f; }
        for (uint32_t b = 0; b < K; ++b) {
            float s = dot16(centroids + (size_t)b * IN_DIM, x);
            int min_p = 0;
            for (int p = 1; p < probe_b; ++p) if (b_sc[p] < b_sc[min_p]) min_p = p;
            if (s > b_sc[min_p]) { b_sc[min_p] = s; top_b[min_p] = (int)b; }
        }

        /* Level 2: Score units ONLY inside winning buckets, pick top-5 */
        int top5[5] = {0, 0, 0, 0, 0};
        float sc5[5] = {-1e9f, -1e9f, -1e9f, -1e9f, -1e9f};
        for (int p = 0; p < probe_b; ++p) {
            int b = top_b[p];
            int32_t s_idx = offsets[b];
            int32_t e_idx = offsets[b + 1];
            for (int32_t pos = s_idx; pos < e_idx; ++pos) {
                int32_t uid = flat_ids[pos];
                float s = dot16(sigs + (size_t)uid * IN_DIM, x);
                total_scanned++;
                int min_i = 0;
                for (int t = 1; t < 5; ++t) if (sc5[t] < sc5[min_i]) min_i = t;
                if (s > sc5[min_i]) { sc5[min_i] = s; top5[min_i] = uid; }
            }
        }

        /* Execute top-5 200-param int8 models in-memory (L3 cache) */
        float out[OUT_DIM] = {0};
        for (int t = 0; t < 5; ++t) {
            int uid = top5[t];
            float uo[OUT_DIM];
            unit_forward(weights + (size_t)uid * UNIT_BYTES, scales[uid], x, uo);
            for (uint32_t o = 0; o < OUT_DIM; ++o) out[o] += uo[o];
        }
        for (uint32_t o = 0; o < OUT_DIM; ++o) {
            if (!isfinite(out[o])) nonfinite++;
            accum_sum += out[o];
        }
    }
    double elapsed_ms = now_ms() - t0;
    double avg_scan = (double)total_scanned / (double)n_queries;

    printf(
        "{\"num_units\":%u,\"weight_bytes\":%zu,\"num_buckets\":%u,\"probe_buckets\":%d,"
        "\"queries\":%d,\"avg_units_scanned\":%.1f,\"scan_reduction_x\":%.2f,"
        "\"total_ms\":%.3f,\"ms_per_query\":%.5f,\"nonfinite\":%d,\"checksum\":%.4f}\n",
        N, (size_t)N * UNIT_BYTES, K, probe_b, n_queries,
        avg_scan, (double)N / (avg_scan > 1.0 ? avg_scan : 1.0),
        elapsed_ms, elapsed_ms / (double)n_queries, nonfinite, accum_sum
    );

    free(top_b); free(b_sc);
    free(weights); free(scales); free(sigs); free(centroids); free(offsets); free(flat_ids);
    return (nonfinite == 0) ? 0 : 5;
}
