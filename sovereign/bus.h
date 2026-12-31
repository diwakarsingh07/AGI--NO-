#ifndef SOVEREIGN_BUS_H
#define SOVEREIGN_BUS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SOV_BUS_DIM        1024
#define SOV_SCRATCH_DIM    4096
#define SOV_PAGE_ALIGN     4096
#define SOV_SIG_DIM        64
#define SOV_NAME_LEN       64
#define SOV_MAX_MODULES    256
#define SOV_MAX_ACTIVE     8

#define SOV_MOD_MAGIC      0x534F564DU  /* "SOVM" */
#define SOV_MOD_VERSION    1U
#define SOV_ROUTER_MAGIC   0x534F5652U  /* "SOVR" */
#define SOV_ROUTER_VERSION 1U
#define SOV_QUANT_INT8_ROW 1U

#define SOV_FLAG_HALTED    (1U << 0)
#define SOV_FLAG_VERIFIED  (1U << 1)
#define SOV_FLAG_LORA      (1U << 2)

/* Standardized thought packet passed between all specialist modules. */
typedef struct {
    float    bus[SOV_BUS_DIM];       /* 4 KB frozen universal latent vector */
    float    confidence;             /* Halt neuron output in [0, 1] */
    uint32_t hop;                    /* Current thinking hop (0..max_hops) */
    uint32_t flags;                  /* Bitmask of SOV_FLAG_* */
    uint32_t active_mod_id;          /* Last module executed */
    uint32_t reserved;
    char     scratch[SOV_SCRATCH_DIM]; /* Discrete buffer for exact code/math */
} LatentPacket;

/* 4 KB page-aligned binary header for every mod_XXXX.bin file. */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t mod_id;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t hidden_dim;
    uint8_t  quant_type;
    uint8_t  domain_id;
    uint8_t  has_lora;
    uint8_t  lora_rank;
    float    halt_bias;
    float    residual_scale;
    uint32_t reserved_align;         /* Explicit 8-byte alignment for hash */
    uint64_t bus_contract_hash;      /* Must match frozen base_io.bin hash */
    float    signature[SOV_SIG_DIM]; /* Router signature in compressed bus space */
    char     name[SOV_NAME_LEN];
    uint8_t  pad[SOV_PAGE_ALIGN - (4*6 + 4 + 4*3 + 8 + 4*SOV_SIG_DIM + SOV_NAME_LEN)];
} ModuleHeader;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(ModuleHeader) == SOV_PAGE_ALIGN, "ModuleHeader must be 4096 bytes");
#endif

/* Compact pinned router binary header (router.bin). */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t in_dim;      /* SOV_BUS_DIM */
    uint32_t sig_dim;     /* SOV_SIG_DIM */
    uint64_t bus_contract_hash;
    float    halt_threshold;
    uint32_t reserved;
    uint8_t  pad[SOV_PAGE_ALIGN - (4*4 + 8 + 4 + 4)];
} RouterHeader;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(RouterHeader) == SOV_PAGE_ALIGN, "RouterHeader must be 4096 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* SOVEREIGN_BUS_H */
