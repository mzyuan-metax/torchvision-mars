#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <ATen/native/cuda/KernelUtils.cuh>

#include "cuda_helpers.h"

#ifdef USE_HPCC
  bool get_hpcc_roi_align_backward_nchw_memory_format() {
    static char const* temp = std::getenv("VISION_ROI_ALIGN_BACKWARD_NCHW");
    return temp != nullptr;
  }

  bool get_hpcc_roi_align_backward_disable_opt0() {
    static char const* temp = std::getenv("VISION_ROI_ALIGN_BACKWARD_DISABLE_OPT0");
    return temp != nullptr;
  }
#endif

namespace vision {
namespace ops {

namespace {
#ifdef USE_HPCC
template<typename scalar_t, int vec_size>
struct alignas(sizeof(scalar_t) * vec_size) aligned_vector {
  scalar_t val[vec_size];
};

template <typename T>
__device__ __forceinline__ T bilinear_interpolate(
    const T* input,
    int height,
    int width,
    T y,
    T x,
    int index /* index for debug only*/) {
  // deal with cases that inverse elements are out of feature map boundary
  if (y < -1.0 || y > height || x < -1.0 || x > width) {
    // empty
    return 0;
  }

  if (y <= 0)
    y = 0;
  if (x <= 0)
    x = 0;

  int y_low = (int)y;
  int x_low = (int)x;
  int y_high;
  int x_high;

  T v1 = 0;
  T v2 = 0;
  T v3 = 0;
  T v4 = 0;

  if (y_low >= height - 1 && x_low >= width - 1) {
    y_low = height - 1;
    x_low = width - 1;
    v1 = input[y_low * width + x_low];
    v2 = v1;
    v3 = v1;
    v4 = v1;
    y = (T)y_low;
    x = (T)x_low;
  } else if (y_low >= height - 1 && x_low < width - 1) {
    y_low = height - 1;
    v1 = input[y_low * width + x_low];
    v2 = input[y_low * width + x_low + 1];
    v3 = v1;
    v4 = v2;
    y = (T)y_low;
  } else if (y_low < height - 1 && x_low >= width - 1) {
    y_high = y_low + 1;
    x_low = width - 1;
    v1 = input[y_low * width + x_low];
    v2 = v1;
    v3 = input[y_high * width + x_low];
    v4 = v3;
    x = (T)x_low;
  } else {
    y_high = y_low + 1;
    v1 = input[y_low * width + x_low];
    v2 = input[y_low * width + x_low + 1];
    v3 = input[y_high * width + x_low];
    v4 = input[y_high * width + x_low + 1];
  }

  T ly = y - y_low;
  T lx = x - x_low;
  T hy = 1. - ly, hx = 1. - lx;
  T w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;

  T val = (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);

  return val;
}
#else
template <typename T>
__device__ T bilinear_interpolate(
    const T* input,
    int height,
    int width,
    T y,
    T x,
    int index /* index for debug only*/) {
  // deal with cases that inverse elements are out of feature map boundary
  if (y < -1.0 || y > height || x < -1.0 || x > width) {
    // empty
    return 0;
  }

  if (y <= 0)
    y = 0;
  if (x <= 0)
    x = 0;

  int y_low = (int)y;
  int x_low = (int)x;
  int y_high;
  int x_high;

  if (y_low >= height - 1) {
    y_high = y_low = height - 1;
    y = (T)y_low;
  } else {
    y_high = y_low + 1;
  }

  if (x_low >= width - 1) {
    x_high = x_low = width - 1;
    x = (T)x_low;
  } else {
    x_high = x_low + 1;
  }

  T ly = y - y_low;
  T lx = x - x_low;
  T hy = 1. - ly, hx = 1. - lx;

  // do bilinear interpolation
  T v1 = input[y_low * width + x_low];
  T v2 = input[y_low * width + x_high];
  T v3 = input[y_high * width + x_low];
  T v4 = input[y_high * width + x_high];
  T w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;

  T val = (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);

  return val;
}
#endif

#ifdef USE_HPCC
template <typename T>
__global__ void roi_align_forward_kernel_impl(
    int nthreads,
    const T* input,
    const T spatial_scale,
    int channels,
    int height,
    int width,
    int pooled_height,
    int pooled_width,
    int sampling_ratio,
    bool aligned,
    const T* rois,
    T* output) {
  CUDA_1D_KERNEL_LOOP(index, nthreads) {
    // (n, c, ph, pw) is an element in the pooled output
    int pw = index % pooled_width;
    int ph = (index / pooled_width) % pooled_height;
    int c = (index / pooled_width / pooled_height) % channels;
    int n = index / pooled_width / pooled_height / channels;

    const T* offset_rois = rois + n * 5;
    int roi_batch_ind = offset_rois[0];
    T or1 = offset_rois[1];
    T or2 = offset_rois[2];
    T or3 = offset_rois[3];
    T or4 = offset_rois[4];

    // Do not using rounding; this implementation detail is critical
    T offset = aligned ? (T)0.5 : (T)0.0;
    T roi_start_w = or1 * spatial_scale - offset;
    T roi_start_h = or2 * spatial_scale - offset;
    T roi_end_w = or3 * spatial_scale - offset;
    T roi_end_h = or4 * spatial_scale - offset;

    T roi_width = roi_end_w - roi_start_w;
    T roi_height = roi_end_h - roi_start_h;
    if (!aligned) {
      // Force malformed ROIs to be 1x1
      roi_width = max(roi_width, (T)1.);
      roi_height = max(roi_height, (T)1.);
    }

    T bin_size_h = static_cast<T>(roi_height) / static_cast<T>(pooled_height);
    T bin_size_w = static_cast<T>(roi_width) / static_cast<T>(pooled_width);

    const T* offset_input =
        input + (roi_batch_ind * channels + c) * height * width;

    // We use roi_bin_grid to sample the grid and mimic integral
    int roi_bin_grid_h = (sampling_ratio > 0)
        ? sampling_ratio
        : ceil(roi_height / pooled_height); // e.g., = 2
    int roi_bin_grid_w =
        (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / pooled_width);

    // We do average (integral) pooling inside a bin
    // When the grid is empty, output zeros.
    const T count = max(roi_bin_grid_h * roi_bin_grid_w, 1); // e.g. = 4

    T output_val = 0.;
    for (int iy = 0; iy < roi_bin_grid_h; iy++) // e.g., iy = 0, 1
    {
      const T y = roi_start_h + ph * bin_size_h +
          static_cast<T>(iy + .5f) * bin_size_h /
              static_cast<T>(roi_bin_grid_h); // e.g., 0.5, 1.5
      for (int ix = 0; ix < roi_bin_grid_w; ix++) {
        const T x = roi_start_w + pw * bin_size_w +
            static_cast<T>(ix + .5f) * bin_size_w /
                static_cast<T>(roi_bin_grid_w);

        T val = bilinear_interpolate(offset_input, height, width, y, x, index);
        output_val += val;
      }
    }
    output_val /= count;

    output[index] = output_val;
  }
}
#else
template <typename T>
__global__ void roi_align_forward_kernel_impl(
    int nthreads,
    const T* input,
    const T spatial_scale,
    int channels,
    int height,
    int width,
    int pooled_height,
    int pooled_width,
    int sampling_ratio,
    bool aligned,
    const T* rois,
    T* output) {
  CUDA_1D_KERNEL_LOOP(index, nthreads) {
    // (n, c, ph, pw) is an element in the pooled output
    int pw = index % pooled_width;
    int ph = (index / pooled_width) % pooled_height;
    int c = (index / pooled_width / pooled_height) % channels;
    int n = index / pooled_width / pooled_height / channels;

    const T* offset_rois = rois + n * 5;
    int roi_batch_ind = offset_rois[0];

    // Do not using rounding; this implementation detail is critical
    T offset = aligned ? (T)0.5 : (T)0.0;
    T roi_start_w = offset_rois[1] * spatial_scale - offset;
    T roi_start_h = offset_rois[2] * spatial_scale - offset;
    T roi_end_w = offset_rois[3] * spatial_scale - offset;
    T roi_end_h = offset_rois[4] * spatial_scale - offset;

    T roi_width = roi_end_w - roi_start_w;
    T roi_height = roi_end_h - roi_start_h;
    if (!aligned) {
      // Force malformed ROIs to be 1x1
      roi_width = max(roi_width, (T)1.);
      roi_height = max(roi_height, (T)1.);
    }

    T bin_size_h = static_cast<T>(roi_height) / static_cast<T>(pooled_height);
    T bin_size_w = static_cast<T>(roi_width) / static_cast<T>(pooled_width);

    const T* offset_input =
        input + (roi_batch_ind * channels + c) * height * width;

    // We use roi_bin_grid to sample the grid and mimic integral
    int roi_bin_grid_h = (sampling_ratio > 0)
        ? sampling_ratio
        : ceil(roi_height / pooled_height); // e.g., = 2
    int roi_bin_grid_w =
        (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / pooled_width);

    // We do average (integral) pooling inside a bin
    // When the grid is empty, output zeros.
    const T count = max(roi_bin_grid_h * roi_bin_grid_w, 1); // e.g. = 4

    T output_val = 0.;
    for (int iy = 0; iy < roi_bin_grid_h; iy++) // e.g., iy = 0, 1
    {
      const T y = roi_start_h + ph * bin_size_h +
          static_cast<T>(iy + .5f) * bin_size_h /
              static_cast<T>(roi_bin_grid_h); // e.g., 0.5, 1.5
      for (int ix = 0; ix < roi_bin_grid_w; ix++) {
        const T x = roi_start_w + pw * bin_size_w +
            static_cast<T>(ix + .5f) * bin_size_w /
                static_cast<T>(roi_bin_grid_w);

        T val = bilinear_interpolate(offset_input, height, width, y, x, index);
        output_val += val;
      }
    }
    output_val /= count;

    output[index] = output_val;
  }
}
#endif

template <typename T>
__device__ void bilinear_interpolate_gradient(
    int height,
    int width,
    T y,
    T x,
    T& w1,
    T& w2,
    T& w3,
    T& w4,
    int& x_low,
    int& x_high,
    int& y_low,
    int& y_high,
    int index /* index for debug only*/) {
  // deal with cases that inverse elements are out of feature map boundary
  if (y < -1.0 || y > height || x < -1.0 || x > width) {
    // empty
    w1 = w2 = w3 = w4 = 0.;
    x_low = x_high = y_low = y_high = -1;
    return;
  }

  if (y <= 0)
    y = 0;
  if (x <= 0)
    x = 0;

  y_low = (int)y;
  x_low = (int)x;

  if (y_low >= height - 1) {
    y_high = y_low = height - 1;
    y = (T)y_low;
  } else {
    y_high = y_low + 1;
  }

  if (x_low >= width - 1) {
    x_high = x_low = width - 1;
    x = (T)x_low;
  } else {
    x_high = x_low + 1;
  }

  T ly = y - y_low;
  T lx = x - x_low;
  T hy = 1. - ly, hx = 1. - lx;

  // reference in forward
  // T v1 = input[y_low * width + x_low];
  // T v2 = input[y_low * width + x_high];
  // T v3 = input[y_high * width + x_low];
  // T v4 = input[y_high * width + x_high];
  // T val = (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);

  w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
}

template <typename T>
__global__ void roi_align_backward_kernel_impl(
    int nthreads,
    const T* grad_output,
    const T spatial_scale,
    int channels,
    int height,
    int width,
    int pooled_height,
    int pooled_width,
    int sampling_ratio,
    bool aligned,
    T* grad_input,
    const T* rois,
    int n_stride,
    int c_stride,
    int h_stride,
    int w_stride,
    const int memory_span) {
  CUDA_1D_KERNEL_LOOP(index, nthreads) {
    // (n, c, ph, pw) is an element in the pooled output
    int pw = index % pooled_width;
    int ph = (index / pooled_width) % pooled_height;
    int c = (index / pooled_width / pooled_height) % channels;
    int n = index / pooled_width / pooled_height / channels;

    const T* offset_rois = rois + n * 5;
    int roi_batch_ind = offset_rois[0];

    // Do not using rounding; this implementation detail is critical
    T offset = aligned ? (T)0.5 : (T)0.0;
    T roi_start_w = offset_rois[1] * spatial_scale - offset;
    T roi_start_h = offset_rois[2] * spatial_scale - offset;
    T roi_end_w = offset_rois[3] * spatial_scale - offset;
    T roi_end_h = offset_rois[4] * spatial_scale - offset;

    T roi_width = roi_end_w - roi_start_w;
    T roi_height = roi_end_h - roi_start_h;
    if (!aligned) {
      // Force malformed ROIs to be 1x1
      roi_width = max(roi_width, (T)1.);
      roi_height = max(roi_height, (T)1.);
    }

    T bin_size_h = static_cast<T>(roi_height) / static_cast<T>(pooled_height);
    T bin_size_w = static_cast<T>(roi_width) / static_cast<T>(pooled_width);

    // We need to index the gradient using the tensor strides to access the
    // correct values.
    const int output_offset = n * n_stride + c * c_stride;
    const T* offset_grad_output = grad_output + output_offset;
    const T grad_output_this_bin =
        offset_grad_output[ph * h_stride + pw * w_stride];

    // We use roi_bin_grid to sample the grid and mimic integral
    int roi_bin_grid_h = (sampling_ratio > 0)
        ? sampling_ratio
        : ceil(roi_height / pooled_height); // e.g., = 2
    int roi_bin_grid_w =
        (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / pooled_width);

    // We do average (integral) pooling inside a bin
    const T count = roi_bin_grid_h * roi_bin_grid_w; // e.g. = 4

    const int input_offset = (roi_batch_ind * channels + c) * height * width;

    for (int iy = 0; iy < roi_bin_grid_h; iy++) // e.g., iy = 0, 1
    {
      const T y = roi_start_h + ph * bin_size_h +
          static_cast<T>(iy + .5f) * bin_size_h /
              static_cast<T>(roi_bin_grid_h); // e.g., 0.5, 1.5
      for (int ix = 0; ix < roi_bin_grid_w; ix++) {
        const T x = roi_start_w + pw * bin_size_w +
            static_cast<T>(ix + .5f) * bin_size_w /
                static_cast<T>(roi_bin_grid_w);

        T w1, w2, w3, w4;
        int x_low, x_high, y_low, y_high;

        bilinear_interpolate_gradient(
            height,
            width,
            y,
            x,
            w1,
            w2,
            w3,
            w4,
            x_low,
            x_high,
            y_low,
            y_high,
            index);

        T g1 = grad_output_this_bin * w1 / count;
        T g2 = grad_output_this_bin * w2 / count;
        T g3 = grad_output_this_bin * w3 / count;
        T g4 = grad_output_this_bin * w4 / count;

        if (x_low >= 0 && x_high >= 0 && y_low >= 0 && y_high >= 0) {
          at::native::fastAtomicAdd(
              grad_input,
              input_offset + y_low * width + x_low,
              memory_span,
              static_cast<T>(g1),
              true);
          at::native::fastAtomicAdd(
              grad_input,
              input_offset + y_low * width + x_high,
              memory_span,
              static_cast<T>(g2),
              true);
          at::native::fastAtomicAdd(
              grad_input,
              input_offset + y_high * width + x_low,
              memory_span,
              static_cast<T>(g3),
              true);
          at::native::fastAtomicAdd(
              grad_input,
              input_offset + y_high * width + x_high,
              memory_span,
              static_cast<T>(g4),
              true);
        } // if
      } // ix
    } // iy
  } // CUDA_1D_KERNEL_LOOP
}


#ifdef USE_HPCC
template <typename T>
__global__ void roi_align_backward_kernel_impl_nhwc(
    int nthreads,
    const T* grad_output,
    const T spatial_scale,
    int channels,
    int height,
    int width,
    int pooled_height,
    int pooled_width,
    int sampling_ratio,
    bool aligned,
    T* grad_input,
    const T* rois,
    int n_stride,
    int c_stride,
    int h_stride,
    int w_stride) {

  int c = threadIdx.x;
  int n = blockIdx.z;
  int pw = blockIdx.x;
  int ph = blockIdx.y;

  const T* offset_rois = rois + n * 5;
  int roi_batch_ind = offset_rois[0];
  T or1 = offset_rois[1];
  T or2 = offset_rois[2];
  T or3 = offset_rois[3];
  T or4 = offset_rois[4];

  // Do not using rounding; this implementation detail is critical
  T offset = aligned ? (T)0.5 : (T)0.0;
  T roi_start_w = or1 * spatial_scale - offset;
  T roi_start_h = or2 * spatial_scale - offset;
  T roi_end_w = or3 * spatial_scale - offset;
  T roi_end_h = or4 * spatial_scale - offset;

  T roi_width = roi_end_w - roi_start_w;
  T roi_height = roi_end_h - roi_start_h;
  if (!aligned) {
    // Force malformed ROIs to be 1x1
    roi_width = max(roi_width, (T)1.);
    roi_height = max(roi_height, (T)1.);
  }

  T bin_size_h = static_cast<T>(roi_height) / static_cast<T>(pooled_height);
  T bin_size_w = static_cast<T>(roi_width) / static_cast<T>(pooled_width);

  // T* offset_grad_input =
  //     grad_input + ((roi_batch_ind * channels + c) * height * width);
  T* offset_grad_input =
      grad_input + (roi_batch_ind * height * width) * channels + c;

  // We need to index the gradient using the tensor strides to access the
  // correct values.
  int output_offset = n * n_stride + c * c_stride;
  const T* offset_grad_output = grad_output + output_offset;
  const T grad_output_this_bin =
      offset_grad_output[ph * h_stride + pw * w_stride];

  // We use roi_bin_grid to sample the grid and mimic integral
  int roi_bin_grid_h = (sampling_ratio > 0)
      ? sampling_ratio
      : ceil(roi_height / pooled_height); // e.g., = 2
  int roi_bin_grid_w =
      (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / pooled_width);

  // We do average (integral) pooling inside a bin
  const T count = roi_bin_grid_h * roi_bin_grid_w; // e.g. = 4

  for (int iy = 0; iy < roi_bin_grid_h; iy++) // e.g., iy = 0, 1
  {
    const T y = roi_start_h + ph * bin_size_h +
        static_cast<T>(iy + .5f) * bin_size_h /
            static_cast<T>(roi_bin_grid_h); // e.g., 0.5, 1.5
    for (int ix = 0; ix < roi_bin_grid_w; ix++) {
      const T x = roi_start_w + pw * bin_size_w +
          static_cast<T>(ix + .5f) * bin_size_w /
              static_cast<T>(roi_bin_grid_w);

      T w1, w2, w3, w4;
      int x_low, x_high, y_low, y_high;

      bilinear_interpolate_gradient(
          height,
          width,
          y,
          x,
          w1,
          w2,
          w3,
          w4,
          x_low,
          x_high,
          y_low,
          y_high,
          0);

      T g_tmp = grad_output_this_bin / count;
      T g1 = g_tmp * w1;
      T g2 = g_tmp * w2;
      T g3 = g_tmp * w3;
      T g4 = g_tmp * w4;

      if (x_low >= 0 && x_high >= 0 && y_low >= 0 && y_high >= 0) {
        gpuAtomicAdd(
            offset_grad_input + (y_low * width + x_low)*channels, static_cast<T>(g1));
        gpuAtomicAdd(
            offset_grad_input + (y_low * width + x_high)*channels, static_cast<T>(g2));
        gpuAtomicAdd(
            offset_grad_input + (y_high * width + x_low)*channels, static_cast<T>(g3));
        gpuAtomicAdd(
            offset_grad_input + (y_high * width + x_high)*channels, static_cast<T>(g4));
      } // if
    } // ix
  } // iy
}

template <typename T,
typename std::enable_if<!std::is_same<T, float>::value, int>::type = 0>
__global__ void roi_align_backward_kernel_impl_opt0(
    int nthreads,
    const T* grad_output,
    const T spatial_scale,
    int channels,
    int height,
    int width,
    int pooled_height,
    int pooled_width,
    int sampling_ratio,
    bool aligned,
    T* grad_input,
    const T* rois,
    int n_stride,
    int c_stride,
    int h_stride,
    int w_stride) {
  assert(0);
}

template <typename T,
typename std::enable_if<std::is_same<T, float>::value, int>::type = 0>
__global__ void roi_align_backward_kernel_impl_opt0(
    int nthreads,
    const T* grad_output,
    const T spatial_scale,
    int channels,
    int height,
    int width,
    int pooled_height,
    int pooled_width,
    int sampling_ratio,
    bool aligned,
    T* grad_input,
    const T* rois,
    int n_stride,
    int c_stride,
    int h_stride,
    int w_stride) {
  using vec_t = aligned_vector<const T, 4>;

  int c = threadIdx.x;
  int n = blockIdx.z;
  int pw = blockIdx.x;
  int ph = blockIdx.y;

  const T* offset_rois = rois + n * 5;
  int roi_batch_ind = offset_rois[0];
  const vec_t offset_rois_vec = *(reinterpret_cast<const vec_t*>(offset_rois + 1));

  T or1 = offset_rois_vec.val[0];
  T or2 = offset_rois_vec.val[1];
  T or3 = offset_rois_vec.val[2];
  T or4 = offset_rois_vec.val[3];

  // Do not using rounding; this implementation detail is critical
  T offset = aligned ? (T)0.5 : (T)0.0;
  T roi_start_w = or1 * spatial_scale - offset;
  T roi_start_h = or2 * spatial_scale - offset;
  T roi_end_w = or3 * spatial_scale - offset;
  T roi_end_h = or4 * spatial_scale - offset;

  T roi_width = roi_end_w - roi_start_w;
  T roi_height = roi_end_h - roi_start_h;
  if (!aligned) {
    // Force malformed ROIs to be 1x1
    roi_width = max(roi_width, (T)1.);
    roi_height = max(roi_height, (T)1.);
  }

  T bin_size_h = static_cast<T>(roi_height) * __builtin_htc_rcpf(static_cast<T>(pooled_height));
  T bin_size_w = static_cast<T>(roi_width) *  __builtin_htc_rcpf(static_cast<T>(pooled_width));

  T* offset_grad_input =
      grad_input + (roi_batch_ind * height * width) * channels + c;

  // We need to index the gradient using the tensor strides to access the
  // correct values.
  int output_offset = n * n_stride + c * c_stride;
  const T* offset_grad_output = grad_output + output_offset;
  const T grad_output_this_bin =
      offset_grad_output[ph * h_stride + pw * w_stride];

  // We use roi_bin_grid to sample the grid and mimic integral
  int roi_bin_grid_h = (sampling_ratio > 0)
      ? sampling_ratio
      : ceil(roi_height / pooled_height); // e.g., = 2
  int roi_bin_grid_w =
      (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / pooled_width);

  // We do average (integral) pooling inside a bin
  const T count = roi_bin_grid_h * roi_bin_grid_w; // e.g. = 4

  for (int iy = 0; iy < roi_bin_grid_h; iy++) // e.g., iy = 0, 1
  {
    const T y = roi_start_h + ph * bin_size_h +
        static_cast<T>(iy + .5f) * bin_size_h * __builtin_htc_rcpf(static_cast<T>(roi_bin_grid_h));
    for (int ix = 0; ix < roi_bin_grid_w; ix++) {
      const T x = roi_start_w + pw * bin_size_w +
          static_cast<T>(ix + .5f) * bin_size_w * __builtin_htc_rcpf(static_cast<T>(roi_bin_grid_w));

      T w1, w2, w3, w4;
      int x_low, x_high, y_low, y_high;

      bilinear_interpolate_gradient(
          height,
          width,
          y,
          x,
          w1,
          w2,
          w3,
          w4,
          x_low,
          x_high,
          y_low,
          y_high,
          0);

      T g_tmp = grad_output_this_bin * __builtin_htc_rcpf(count);
      T g1 = g_tmp * w1;
      T g2 = g_tmp * w2;
      T g3 = g_tmp * w3;
      T g4 = g_tmp * w4;

      if (x_low >= 0 && x_high >= 0 && y_low >= 0 && y_high >= 0) {
        gpuAtomicAdd(
            offset_grad_input + (y_low * width + x_low)*channels, static_cast<T>(g1));
        gpuAtomicAdd(
            offset_grad_input + (y_low * width + x_high)*channels, static_cast<T>(g2));
        gpuAtomicAdd(
            offset_grad_input + (y_high * width + x_low)*channels, static_cast<T>(g3));
        gpuAtomicAdd(
            offset_grad_input + (y_high * width + x_high)*channels, static_cast<T>(g4));
      } // if
    } // ix
  } // iy
}

#endif


at::Tensor roi_align_forward_kernel(
    const at::Tensor& input,
    const at::Tensor& rois,
    double spatial_scale,
    int64_t pooled_height,
    int64_t pooled_width,
    int64_t sampling_ratio,
    bool aligned) {
  TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
  TORCH_CHECK(rois.is_cuda(), "rois must be a CUDA tensor");
  TORCH_CHECK(rois.size(1) == 5, "rois must have shape as Tensor[K, 5]");

  at::TensorArg input_t{input, "input", 1}, rois_t{rois, "rois", 2};

  at::CheckedFrom c = "roi_align_forward_kernel";
  at::checkAllSameGPU(c, {input_t, rois_t});
  at::checkAllSameType(c, {input_t, rois_t});

  at::cuda::CUDAGuard device_guard(input.device());

  auto num_rois = rois.size(0);
  auto channels = input.size(1);
  auto height = input.size(2);
  auto width = input.size(3);

  at::Tensor output = at::zeros(
      {num_rois, channels, pooled_height, pooled_width}, input.options());

  auto output_size = num_rois * pooled_height * pooled_width * channels;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  dim3 grid(std::min(
      ceil_div(static_cast<int64_t>(output_size), static_cast<int64_t>(512)),
      static_cast<int64_t>(4096)));
  dim3 block(512);

  if (output.numel() == 0) {
    AT_CUDA_CHECK(cudaGetLastError());
    return output;
  }

  auto input_ = input.contiguous(), rois_ = rois.contiguous();
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(
      input.scalar_type(), "roi_align_forward_kernel", [&] {
        roi_align_forward_kernel_impl<scalar_t><<<grid, block, 0, stream>>>(
            output_size,
            input_.data_ptr<scalar_t>(),
            spatial_scale,
            channels,
            height,
            width,
            pooled_height,
            pooled_width,
            sampling_ratio,
            aligned,
            rois_.data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>());
      });
  AT_CUDA_CHECK(cudaGetLastError());
  return output;
}

#if defined(USE_HPCC)
#include<sstream>
void print_roi_align_backward_info(
    const at::Tensor& grad,
    const at::Tensor& rois,
    double spatial_scale,
    int64_t pooled_height,
    int64_t pooled_width,
    int64_t batch_size,
    int64_t channels,
    int64_t height,
    int64_t width,
    int64_t sampling_ratio,
    bool aligned) {
  using namespace std;
  std::ostringstream oss;

  oss << "roi_align_backward:";
  oss << "grad shape(";
  for (int64_t i = 0; i < grad.dim(); ++i)
      oss << to_string(grad.size(i)) << ",";
  oss << ") stride(";
  for (int64_t i = 0; i < grad.dim(); ++i)
      oss << to_string(grad.stride(i)) << ",";
  oss << ") dtype:" << c10::str(grad.scalar_type()) <<",";

  oss << "rois shape(";
  for (int64_t i = 0; i < rois.dim(); ++i)
      oss << to_string(rois.size(i)) << ",";
  oss << ") stride(";
  for (int64_t i = 0; i < rois.dim(); ++i)
      oss << to_string(rois.stride(i)) << ",";
  oss << ") dtype:" << c10::str(rois.scalar_type()) <<",";

  oss << "spatial_scale:" << to_string(spatial_scale) <<",";
  oss << "pooled_height:" << to_string(pooled_height) <<",";
  oss << "pooled_width:" << to_string(pooled_width) <<",";
  oss << "batch_size:" << to_string(batch_size) <<",";
  oss << "channels:" << to_string(channels) <<",";
  oss << "height:" << to_string(height) <<",";
  oss << "width:" << to_string(width) <<",";
  oss << "sampling_ratio:" << to_string(sampling_ratio) <<",";
  oss << "aligned:" << to_string(aligned) <<",\n";
  printf(oss.str().c_str());
}
#endif

at::Tensor roi_align_backward_kernel(
    const at::Tensor& grad,
    const at::Tensor& rois,
    double spatial_scale,
    int64_t pooled_height,
    int64_t pooled_width,
    int64_t batch_size,
    int64_t channels,
    int64_t height,
    int64_t width,
    int64_t sampling_ratio,
    bool aligned) {
#if defined(USE_HPCC)
    static char const* temp = std::getenv("VISION_ENABLE_ROI_ALIGN_BACKWARD_INFO");
    if (temp) {
      print_roi_align_backward_info(
        grad,
        rois,
        spatial_scale,
        pooled_height,
        pooled_width,
        batch_size,
        channels,
        height,
        width,
        sampling_ratio,
        aligned);
    }
#endif
  TORCH_CHECK(grad.is_cuda(), "grad must be a CUDA tensor");
  TORCH_CHECK(rois.is_cuda(), "rois must be a CUDA tensor");

  at::TensorArg grad_t{grad, "grad", 1}, rois_t{rois, "rois", 2};

  at::CheckedFrom c = "roi_align_backward_kernel";
  at::checkAllSameGPU(c, {grad_t, rois_t});
  at::checkAllSameType(c, {grad_t, rois_t});

  at::cuda::CUDAGuard device_guard(grad.device());

  at::Tensor grad_input =
      at::zeros({batch_size, channels, height, width}, grad.options());

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  dim3 grid(std::min(
      ceil_div(static_cast<int64_t>(grad.numel()), static_cast<int64_t>(512)),
      static_cast<int64_t>(4096)));
  dim3 block(512);

  // handle possibly empty gradients
  if (grad.numel() == 0) {
    AT_CUDA_CHECK(cudaGetLastError());
    return grad_input;
  }

  int n_stride = grad.stride(0);
  int c_stride = grad.stride(1);
  int h_stride = grad.stride(2);
  int w_stride = grad.stride(3);

  at::globalContext().alertNotDeterministic("roi_align_backward_kernel");

  auto rois_ = rois.contiguous();
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(
      grad.scalar_type(), "roi_align_backward_kernel", [&] {
#ifdef USE_HPCC
        bool is_nhwc_opt = (!get_hpcc_roi_align_backward_nchw_memory_format()) && \
          grad.suggest_memory_format() == at::MemoryFormat::Contiguous && channels <= 512;
        bool is_opt0 = std::is_same<scalar_t, float>::value && channels <= 1024 &&
                       (!get_hpcc_roi_align_backward_disable_opt0());
                if (is_nhwc_opt) {
          dim3 grid_(pooled_width, pooled_height, rois_.size(0));
          dim3 block_(channels);
          grad_input.unsafeGetTensorImpl()->empty_tensor_restride(at::MemoryFormat::ChannelsLast);
          roi_align_backward_kernel_impl_nhwc<scalar_t><<<grid_, block_, 0, stream>>>(
            grad.numel(),
            grad.data_ptr<scalar_t>(),
            spatial_scale,
            channels,
            height,
            width,
            pooled_height,
            pooled_width,
            sampling_ratio,
            aligned,
            grad_input.data_ptr<scalar_t>(),
            rois_.data_ptr<scalar_t>(),
            n_stride,
            c_stride,
            h_stride,
            w_stride);
        } else if (is_opt0) {
          dim3 grid_(pooled_width, pooled_height, rois_.size(0));
          dim3 block_(channels);
          grad_input.unsafeGetTensorImpl()->empty_tensor_restride(at::MemoryFormat::ChannelsLast);
          roi_align_backward_kernel_impl_opt0<scalar_t><<<grid_, block_, 0, stream>>>(
            grad.numel(),
            grad.data_ptr<scalar_t>(),
            spatial_scale,
            channels,
            height,
            width,
            pooled_height,
            pooled_width,
            sampling_ratio,
            aligned,
            grad_input.data_ptr<scalar_t>(),
            rois_.data_ptr<scalar_t>(),
            n_stride,
            c_stride,
            h_stride,
            w_stride);
        } else {
#endif
        roi_align_backward_kernel_impl<scalar_t><<<grid, block, 0, stream>>>(
            grad.numel(),
            grad.data_ptr<scalar_t>(),
            spatial_scale,
            channels,
            height,
            width,
            pooled_height,
            pooled_width,
            sampling_ratio,
            aligned,
            grad_input.data_ptr<scalar_t>(),
            rois_.data_ptr<scalar_t>(),
            n_stride,
            c_stride,
            h_stride,
            w_stride,
            grad_input.numel());
#ifdef USE_HPCC
        }
#endif
      });
  AT_CUDA_CHECK(cudaGetLastError());
  return grad_input;
}

} // namespace

TORCH_LIBRARY_IMPL(torchvision, CUDA, m) {
  m.impl(
      TORCH_SELECTIVE_NAME("torchvision::roi_align"),
      TORCH_FN(roi_align_forward_kernel));
  m.impl(
      TORCH_SELECTIVE_NAME("torchvision::_roi_align_backward"),
      TORCH_FN(roi_align_backward_kernel));
}

} // namespace ops
} // namespace vision
