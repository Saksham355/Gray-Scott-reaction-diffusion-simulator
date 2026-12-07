#include <metal_stdlib>
using namespace metal;

struct SimulationParameters {
  uint width;
  uint height;
  float diffusion_u;
  float diffusion_v;
  float feed;
  float kill;
  float time_step;
};

kernel void gray_scott_step(
    device const float2 *input [[buffer(0)]],
    device float2 *output [[buffer(1)]],
    constant SimulationParameters &parameters [[buffer(2)]],
    uint2 position [[thread_position_in_grid]]) {
  if (position.x >= parameters.width || position.y >= parameters.height) {
    return;
  }

  const uint left = position.x == 0 ? parameters.width - 1 : position.x - 1;
  const uint right = position.x + 1 == parameters.width ? 0 : position.x + 1;
  const uint up = position.y == 0 ? parameters.height - 1 : position.y - 1;
  const uint down = position.y + 1 == parameters.height ? 0 : position.y + 1;
  const uint width = parameters.width;
  const uint index = position.y * width + position.x;

  const float2 center = input[index];
  const float2 cardinal = input[position.y * width + left]
      + input[position.y * width + right]
      + input[up * width + position.x]
      + input[down * width + position.x];
  const float2 diagonal = input[up * width + left]
      + input[up * width + right]
      + input[down * width + left]
      + input[down * width + right];
  const float2 laplacian = -center + 0.2f * cardinal + 0.05f * diagonal;

  const float reaction = center.x * center.y * center.y;
  const float next_u = center.x + parameters.time_step *
      (parameters.diffusion_u * laplacian.x - reaction
       + parameters.feed * (1.0f - center.x));
  const float next_v = center.y + parameters.time_step *
      (parameters.diffusion_v * laplacian.y + reaction
       - (parameters.feed + parameters.kill) * center.y);
  output[index] = float2(clamp(next_u, 0.0f, 1.0f),
                         clamp(next_v, 0.0f, 1.0f));
}
