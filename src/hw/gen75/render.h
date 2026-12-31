/* Flat-colour 2D triangles into a linear R32G32B32A32_UINT image on Gen7.5.
 * No vertex shader, depth, blending or textures yet. */
#ifndef HSW_GEN75_RENDER_H
#define HSW_GEN75_RENDER_H

#include "../../kmt/hsw_kmt.h"

#define GEN75_MAX_VERTICES 1024

typedef enum {
    GEN75_TRIANGLES = 0x04,     /* three vertices per triangle */
    GEN75_RECTANGLE = 0x0F      /* three corners of an axis-aligned rectangle */
} gen75_topology;

typedef struct {
    hsw_device *dev;
    hsw_bo bo;                  /* state, shader, vertices and the image */
    UINT32 *batch;
    UINT width, height;
    UINT32 *pixels;             /* width * height * 4 dwords */
} gen75_renderer;

/* width and height up to 4096. Returns 0 on success. */
int gen75_init(gen75_renderer *r, hsw_device *dev, UINT width, UINT height);

/* xy holds count screen-space positions, two floats each. Waits for the GPU. */
int gen75_draw(gen75_renderer *r, gen75_topology topology, const float *xy, UINT count,
               const UINT32 color[4]);

#endif
