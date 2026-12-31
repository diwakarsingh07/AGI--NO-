#ifndef SOVEREIGN_MMAP_LOADER_H
#define SOVEREIGN_MMAP_LOADER_H

#include <stddef.h>
#include <stdint.h>
#include "bus.h"

typedef struct {
    void*    base;         /* Mapped virtual address */
    size_t   file_size;    /* Mapped byte length */
    void*    os_handle;    /* File handle (Windows) or unused */
    void*    map_handle;   /* Mapping handle (Windows) or unused */
    int      fd;           /* File descriptor (POSIX) or -1 */
    double   map_ms;       /* Time spent mapping this file in ms */
    char     path[512];
} MappedFile;

typedef struct {
    MappedFile          file;
    const ModuleHeader* hdr;
    const int8_t*       w1;       /* [hidden_dim, in_dim] */
    const float*        s1;       /* [hidden_dim] per-row scales */
    const float*        b1;       /* [hidden_dim] */
    const int8_t*       w2;       /* [out_dim, hidden_dim] */
    const float*        s2;       /* [out_dim] per-row scales */
    const float*        b2;       /* [out_dim] */
    const float*        halt_w;   /* [out_dim] */
    const float*        lora_a;   /* [lora_rank, in_dim] or NULL */
    const float*        lora_b;   /* [out_dim, lora_rank] or NULL */
    float               lora_scale;
} MappedModule;

typedef struct {
    MappedFile          file;
    const RouterHeader* hdr;
    const float*        proj_w;   /* [sig_dim, in_dim] */
    const float*        proj_b;   /* [sig_dim] */
} MappedRouter;

double sovereign_now_ms(void);
size_t sovereign_expected_mod_size(uint32_t in_dim, uint32_t out_dim, uint32_t hidden_dim, uint8_t has_lora, uint8_t lora_rank);

int  sovereign_map_file_ro(const char* path, MappedFile* out);
void sovereign_unmap_file(MappedFile* mf);

int  sovereign_load_module(const char* path, MappedModule* out, char* err, size_t err_cap);
void sovereign_unload_module(MappedModule* mod);

int  sovereign_load_router(const char* path, MappedRouter* out, char* err, size_t err_cap);
void sovereign_unload_router(MappedRouter* router);

#endif /* SOVEREIGN_MMAP_LOADER_H */
