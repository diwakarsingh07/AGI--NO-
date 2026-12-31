#include "mmap_loader.h"

#include <stdio.h>
#include <string.h>

#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
#else
  #include <fcntl.h>
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <time.h>
  #include <unistd.h>
#endif

double sovereign_now_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER counter;
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
#endif
}

size_t sovereign_expected_mod_size(
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t hidden_dim,
    uint8_t  has_lora,
    uint8_t  lora_rank
) {
    size_t sz = SOV_PAGE_ALIGN;
    sz += (size_t)hidden_dim * (size_t)in_dim;               /* W1 int8 */
    sz += (size_t)hidden_dim * sizeof(float);                /* S1 f32 */
    sz += (size_t)hidden_dim * sizeof(float);                /* B1 f32 */
    sz += (size_t)out_dim * (size_t)hidden_dim;              /* W2 int8 */
    sz += (size_t)out_dim * sizeof(float);                   /* S2 f32 */
    sz += (size_t)out_dim * sizeof(float);                   /* B2 f32 */
    sz += (size_t)out_dim * sizeof(float);                   /* halt_w f32 */
    if (has_lora && lora_rank > 0) {
        sz += sizeof(float);                                 /* lora_scale */
        sz += (size_t)lora_rank * (size_t)in_dim * sizeof(float);  /* A */
        sz += (size_t)out_dim * (size_t)lora_rank * sizeof(float); /* B */
    }
    return sz;
}

int sovereign_map_file_ro(const char* path, MappedFile* out) {
    double t0 = sovereign_now_ms();
    memset(out, 0, sizeof(*out));
    out->fd = -1;
    strncpy(out->path, path, sizeof(out->path) - 1);

#ifdef _WIN32
    HANDLE fh = CreateFileA(
        path, GENERIC_READ, FILE_SHARE_READ, NULL,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, NULL
    );
    if (fh == INVALID_HANDLE_VALUE) {
        return -1;
    }
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(fh, &fsz) || fsz.QuadPart <= 0) {
        CloseHandle(fh);
        return -2;
    }
    HANDLE mh = CreateFileMappingA(fh, NULL, PAGE_READONLY, 0, 0, NULL);
    if (mh == NULL) {
        CloseHandle(fh);
        return -3;
    }
    void* addr = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (addr == NULL) {
        CloseHandle(mh);
        CloseHandle(fh);
        return -4;
    }
    out->os_handle = fh;
    out->map_handle = mh;
    out->base = addr;
    out->file_size = (size_t)fsz.QuadPart;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return -2;
    }
    void* addr = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) {
        close(fd);
        return -3;
    }
    out->fd = fd;
    out->base = addr;
    out->file_size = (size_t)st.st_size;
#endif
    out->map_ms = sovereign_now_ms() - t0;
    return 0;
}

void sovereign_unmap_file(MappedFile* mf) {
    if (!mf || !mf->base) {
        return;
    }
#ifdef _WIN32
    UnmapViewOfFile(mf->base);
    if (mf->map_handle) CloseHandle((HANDLE)mf->map_handle);
    if (mf->os_handle)  CloseHandle((HANDLE)mf->os_handle);
#else
    munmap(mf->base, mf->file_size);
    if (mf->fd >= 0) close(mf->fd);
#endif
    memset(mf, 0, sizeof(*mf));
    mf->fd = -1;
}

int sovereign_load_module(const char* path, MappedModule* out, char* err, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    out->file.fd = -1;

    int rc = sovereign_map_file_ro(path, &out->file);
    if (rc != 0) {
        snprintf(err, err_cap, "mmap failed (rc=%d) for %s", rc, path);
        return -1;
    }
    if (out->file.file_size < SOV_PAGE_ALIGN) {
        snprintf(err, err_cap, "file smaller than 4KB header: %s", path);
        sovereign_unmap_file(&out->file);
        return -2;
    }

    const ModuleHeader* h = (const ModuleHeader*)out->file.base;
    if (h->magic != SOV_MOD_MAGIC || h->version != SOV_MOD_VERSION) {
        snprintf(err, err_cap, "bad magic/version in %s", path);
        sovereign_unmap_file(&out->file);
        return -3;
    }
    if (h->in_dim != SOV_BUS_DIM || h->out_dim != SOV_BUS_DIM || h->hidden_dim == 0) {
        snprintf(err, err_cap, "invalid dimensions in %s", path);
        sovereign_unmap_file(&out->file);
        return -4;
    }
    if (h->quant_type != SOV_QUANT_INT8_ROW) {
        snprintf(err, err_cap, "unsupported quant_type=%u in %s", (unsigned)h->quant_type, path);
        sovereign_unmap_file(&out->file);
        return -5;
    }

    size_t expected = sovereign_expected_mod_size(h->in_dim, h->out_dim, h->hidden_dim, h->has_lora, h->lora_rank);
    if (out->file.file_size < expected) {
        snprintf(err, err_cap, "truncated module %s (got %zu, need %zu)", path, out->file.file_size, expected);
        sovereign_unmap_file(&out->file);
        return -6;
    }

    const uint8_t* ptr = (const uint8_t*)out->file.base + SOV_PAGE_ALIGN;
    out->hdr = h;
    out->w1 = (const int8_t*)ptr;
    ptr += (size_t)h->hidden_dim * (size_t)h->in_dim;
    out->s1 = (const float*)ptr;
    ptr += (size_t)h->hidden_dim * sizeof(float);
    out->b1 = (const float*)ptr;
    ptr += (size_t)h->hidden_dim * sizeof(float);
    out->w2 = (const int8_t*)ptr;
    ptr += (size_t)h->out_dim * (size_t)h->hidden_dim;
    out->s2 = (const float*)ptr;
    ptr += (size_t)h->out_dim * sizeof(float);
    out->b2 = (const float*)ptr;
    ptr += (size_t)h->out_dim * sizeof(float);
    out->halt_w = (const float*)ptr;
    ptr += (size_t)h->out_dim * sizeof(float);

    if (h->has_lora && h->lora_rank > 0) {
        out->lora_scale = *(const float*)ptr;
        ptr += sizeof(float);
        out->lora_a = (const float*)ptr;
        ptr += (size_t)h->lora_rank * (size_t)h->in_dim * sizeof(float);
        out->lora_b = (const float*)ptr;
    }
    return 0;
}

void sovereign_unload_module(MappedModule* mod) {
    if (!mod) return;
    sovereign_unmap_file(&mod->file);
    memset(mod, 0, sizeof(*mod));
    mod->file.fd = -1;
}

int sovereign_load_router(const char* path, MappedRouter* out, char* err, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    out->file.fd = -1;

    int rc = sovereign_map_file_ro(path, &out->file);
    if (rc != 0) {
        snprintf(err, err_cap, "router mmap failed (rc=%d) for %s", rc, path);
        return -1;
    }
    if (out->file.file_size < SOV_PAGE_ALIGN) {
        snprintf(err, err_cap, "router file too small: %s", path);
        sovereign_unmap_file(&out->file);
        return -2;
    }
    const RouterHeader* h = (const RouterHeader*)out->file.base;
    if (h->magic != SOV_ROUTER_MAGIC || h->version != SOV_ROUTER_VERSION ||
        h->in_dim != SOV_BUS_DIM || h->sig_dim != SOV_SIG_DIM) {
        snprintf(err, err_cap, "invalid router header in %s", path);
        sovereign_unmap_file(&out->file);
        return -3;
    }
    size_t expected = SOV_PAGE_ALIGN
        + (size_t)h->sig_dim * (size_t)h->in_dim * sizeof(float)
        + (size_t)h->sig_dim * sizeof(float);
    if (out->file.file_size < expected) {
        snprintf(err, err_cap, "truncated router file %s", path);
        sovereign_unmap_file(&out->file);
        return -4;
    }
    const uint8_t* ptr = (const uint8_t*)out->file.base + SOV_PAGE_ALIGN;
    out->hdr = h;
    out->proj_w = (const float*)ptr;
    ptr += (size_t)h->sig_dim * (size_t)h->in_dim * sizeof(float);
    out->proj_b = (const float*)ptr;
    return 0;
}

void sovereign_unload_router(MappedRouter* router) {
    if (!router) return;
    sovereign_unmap_file(&router->file);
    memset(router, 0, sizeof(*router));
    router->file.fd = -1;
}
