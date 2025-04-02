Welcome to the mpimpy wiki!

The mPimPy package incorporates three simulation function modules: memmat, memmatfp, and memmatdp. The first two utilize 
a bit-slicing strategy, while the memmatdp module is implemented based on the differential pair method. The key distinction 
between them is that memmat and memmatdp employ signed fixed-point quantization to preprocess data before mapping. 
Regardless of whether the original data is fixed-point or floating-point, it is uniformly quantized into a specified bit-width 
signed integer. Conversely, memmatfp handles floating-point numbers and preprocesses them through block pre-alignment, 
converting these numbers into pseudo-floating point numbers with separate exponent and mantissa, as depicted in Figure 5. 
All modules come equipped with numerical restoration functions, converting all computation results back to FP64 
floating-point numbers. Additionally, the operand matrix is divided into several block matrices to accommodate the array size, 
as illustrated in Figure 5(d).

![tup](https://github.com/lanceyang694/mpimpy/blob/main/docs/Figures/Figure5.png)


# Version difference
