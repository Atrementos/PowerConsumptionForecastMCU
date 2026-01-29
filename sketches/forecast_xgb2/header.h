
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#if defined(_MSC_VER)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

#define N_TARGET 1
#define MAX_N_CLASS 1

union Entry
{
  int missing;
  float fvalue;
  int qvalue;
};

EXPORT int32_t get_num_target(void);
EXPORT void get_num_class(int32_t *out);
EXPORT int32_t get_num_feature(void);
EXPORT const char *get_threshold_type(void);
EXPORT const char *get_leaf_output_type(void);
EXPORT void predict(union Entry *data, int pred_margin, float *result);
void postprocess(float *result);
int quantize(float val, unsigned fid);
void predict_unit0(union Entry *data, float *result);
