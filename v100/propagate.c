// Forward chaining over immutable CSR node -> rule incidence lists.
// trace[v] is 0 for unknown, UINT32_MAX for given, rule id + 1 otherwise.
#include <stdint.h>
#include <stdlib.h>

int propagate(uint32_t n, uint32_t m, uint32_t links,
              const uint32_t *offset, const uint32_t *incident,
              const uint32_t *head, const uint32_t *arity,
              const uint32_t *givens, uint32_t count, uint32_t *trace) {
    if (!n || m == UINT32_MAX || offset[0] || offset[n] != links) return -1;
    uint32_t *queue = calloc(n, sizeof *queue);
    uint32_t *left = calloc(m ? m : 1, sizeof *left);
    int status = -1;
    if (!queue || !left) { status = -2; goto finish; }
    for (uint32_t r = 0; r < m; ++r) {
        if (!arity[r] || head[r] >= n) goto finish;
        left[r] = arity[r];
    }
    uint32_t end = 0;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t v = givens[i];
        if (v >= n) goto finish;
        if (!trace[v]) {
            trace[v] = UINT32_MAX;
            queue[end++] = v;
        }
    }
    for (uint32_t i = 0; i < end; ++i) {
        uint32_t v = queue[i];
        if (offset[v] > offset[v+1] || offset[v+1] > links) goto finish;
        for (uint32_t j = offset[v]; j < offset[v+1]; ++j) {
            uint32_t r = incident[j];
            if (r >= m || !left[r]) goto finish;
            if (!--left[r] && !trace[head[r]]) {
                trace[head[r]] = r + 1;
                queue[end++] = head[r];
            }
        }
    }
    status = 0;
finish:
    free(queue);
    free(left);
    return status;
}
