#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Cell {
  float u;
  float v;
};

struct SimulationParameters {
  uint32_t width;
  uint32_t height;
  float diffusion_u;
  float diffusion_v;
  float feed;
  float kill;
  float time_step;
};

struct Options {
  uint32_t width = 512;
  uint32_t height = 512;
  uint32_t steps = 1000;
  uint32_t seed = 17;
  uint32_t patches = 20;
  uint32_t sample_every = 100;
  std::string preset = "spots";
  std::string backend = "gpu";
  std::string output = "artifacts/run";
  bool verify = false;
};

struct Metrics {
  uint32_t step;
  double mean_v;
  float max_v;
  double active_fraction;
};

void PrintUsage() {
  std::cout
      << "Usage: reaction_diffusion [options]\n"
      << "  --width N           Image width (default: 512)\n"
      << "  --height N          Image height (default: 512)\n"
      << "  --steps N           Simulation iterations (default: 1000)\n"
      << "  --seed N            Initial patch RNG seed (default: 17)\n"
      << "  --patches N         Number of seeded patches (default: 20)\n"
      << "  --sample-every N    Metrics interval (default: 100)\n"
      << "  --preset NAME       spots, stripes, or waves\n"
      << "  --backend NAME      gpu or cpu (default: gpu)\n"
      << "  --output PREFIX     Output file prefix (default: artifacts/run)\n"
      << "  --verify            Compare GPU and CPU on a small test\n"
      << "  --help              Show this message\n";
}

uint32_t ParseUnsigned(const std::string& value, const char* name) {
  size_t consumed = 0;
  unsigned long parsed = std::stoul(value, &consumed);
  if (consumed != value.size() || parsed == 0 || parsed > UINT32_MAX) {
    throw std::invalid_argument(std::string("Invalid value for ") + name);
  }
  return static_cast<uint32_t>(parsed);
}

Options ParseArguments(int argc, const char* argv[]) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "--help") {
      PrintUsage();
      std::exit(0);
    }
    if (key == "--verify") {
      options.verify = true;
      continue;
    }
    if (i + 1 >= argc) {
      throw std::invalid_argument("Missing value for " + key);
    }
    const std::string value = argv[++i];
    if (key == "--width") options.width = ParseUnsigned(value, "--width");
    else if (key == "--height") options.height = ParseUnsigned(value, "--height");
    else if (key == "--steps") options.steps = ParseUnsigned(value, "--steps");
    else if (key == "--seed") options.seed = ParseUnsigned(value, "--seed");
    else if (key == "--patches") options.patches = ParseUnsigned(value, "--patches");
    else if (key == "--sample-every") {
      options.sample_every = ParseUnsigned(value, "--sample-every");
    } else if (key == "--preset") options.preset = value;
    else if (key == "--backend") options.backend = value;
    else if (key == "--output") options.output = value;
    else throw std::invalid_argument("Unknown option: " + key);
  }
  if (options.width < 8 || options.height < 8 ||
      static_cast<uint64_t>(options.width) * options.height > 16'777'216) {
    throw std::invalid_argument("Image size must be at least 8x8 and at most 16M pixels");
  }
  if (options.backend != "gpu" && options.backend != "cpu") {
    throw std::invalid_argument("--backend must be gpu or cpu");
  }
  if (options.preset != "spots" && options.preset != "stripes" &&
      options.preset != "waves") {
    throw std::invalid_argument("--preset must be spots, stripes, or waves");
  }
  return options;
}

SimulationParameters ParametersFor(const Options& options) {
  SimulationParameters parameters = {options.width, options.height,
                                     0.16f, 0.08f, 0.0367f, 0.0649f, 1.0f};
  if (options.preset == "stripes") {
    parameters.feed = 0.022f;
    parameters.kill = 0.051f;
  } else if (options.preset == "waves") {
    parameters.feed = 0.014f;
    parameters.kill = 0.054f;
  }
  return parameters;
}

std::vector<Cell> MakeInitialState(const Options& options) {
  std::vector<Cell> cells(static_cast<size_t>(options.width) * options.height,
                          Cell{1.0f, 0.0f});
  std::mt19937 generator(options.seed);
  std::uniform_int_distribution<uint32_t> x_dist(0, options.width - 1);
  std::uniform_int_distribution<uint32_t> y_dist(0, options.height - 1);
  std::uniform_int_distribution<uint32_t> radius_dist(4, 11);
  for (uint32_t patch = 0; patch < options.patches; ++patch) {
    const int x_center = static_cast<int>(x_dist(generator));
    const int y_center = static_cast<int>(y_dist(generator));
    const int radius = static_cast<int>(radius_dist(generator));
    for (int dy = -radius; dy <= radius; ++dy) {
      for (int dx = -radius; dx <= radius; ++dx) {
        const int x = (x_center + dx + static_cast<int>(options.width)) %
                      static_cast<int>(options.width);
        const int y = (y_center + dy + static_cast<int>(options.height)) %
                      static_cast<int>(options.height);
        cells[static_cast<size_t>(y) * options.width + x] = {0.5f, 0.25f};
      }
    }
  }
  return cells;
}

Metrics Measure(const std::vector<Cell>& cells, uint32_t step) {
  double sum = 0.0;
  float maximum = 0.0f;
  size_t active = 0;
  for (const Cell& cell : cells) {
    sum += cell.v;
    maximum = std::max(maximum, cell.v);
    active += cell.v > 0.1f;
  }
  return {step, sum / cells.size(), maximum,
          static_cast<double>(active) / cells.size()};
}

void StepCpu(const std::vector<Cell>& input, std::vector<Cell>* output,
             const SimulationParameters& p) {
  for (uint32_t y = 0; y < p.height; ++y) {
    const uint32_t up = y == 0 ? p.height - 1 : y - 1;
    const uint32_t down = y + 1 == p.height ? 0 : y + 1;
    for (uint32_t x = 0; x < p.width; ++x) {
      const uint32_t left = x == 0 ? p.width - 1 : x - 1;
      const uint32_t right = x + 1 == p.width ? 0 : x + 1;
      const Cell center = input[static_cast<size_t>(y) * p.width + x];
      const Cell cardinal[] = {
          input[static_cast<size_t>(y) * p.width + left],
          input[static_cast<size_t>(y) * p.width + right],
          input[static_cast<size_t>(up) * p.width + x],
          input[static_cast<size_t>(down) * p.width + x]};
      const Cell diagonal[] = {
          input[static_cast<size_t>(up) * p.width + left],
          input[static_cast<size_t>(up) * p.width + right],
          input[static_cast<size_t>(down) * p.width + left],
          input[static_cast<size_t>(down) * p.width + right]};
      float laplacian_u = -center.u;
      float laplacian_v = -center.v;
      for (const Cell& cell : cardinal) {
        laplacian_u += 0.2f * cell.u;
        laplacian_v += 0.2f * cell.v;
      }
      for (const Cell& cell : diagonal) {
        laplacian_u += 0.05f * cell.u;
        laplacian_v += 0.05f * cell.v;
      }
      const float reaction = center.u * center.v * center.v;
      const float next_u = center.u + p.time_step *
          (p.diffusion_u * laplacian_u - reaction + p.feed * (1.0f - center.u));
      const float next_v = center.v + p.time_step *
          (p.diffusion_v * laplacian_v + reaction - (p.feed + p.kill) * center.v);
      (*output)[static_cast<size_t>(y) * p.width + x] = {
          std::clamp(next_u, 0.0f, 1.0f), std::clamp(next_v, 0.0f, 1.0f)};
    }
  }
}

std::vector<Cell> RunCpu(std::vector<Cell> state, const SimulationParameters& p,
                         uint32_t steps, uint32_t sample_every,
                         std::vector<Metrics>* metrics) {
  std::vector<Cell> next(state.size());
  for (uint32_t step = 1; step <= steps; ++step) {
    StepCpu(state, &next, p);
    state.swap(next);
    if (metrics && (step % sample_every == 0 || step == steps)) {
      metrics->push_back(Measure(state, step));
    }
  }
  return state;
}

std::vector<Cell> RunGpu(const std::vector<Cell>& initial,
                         const SimulationParameters& p, uint32_t steps,
                         uint32_t sample_every, const std::filesystem::path& shader,
                         std::vector<Metrics>* metrics, std::string* device_name) {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  if (!device) throw std::runtime_error("No Metal GPU device is available");
  if (device_name) *device_name = [[device name] UTF8String];
  id<MTLCommandQueue> queue = [device newCommandQueue];
  NSString* shader_source = [NSString stringWithContentsOfFile:
      [NSString stringWithUTF8String:shader.c_str()]
      encoding:NSUTF8StringEncoding error:nil];
  if (!shader_source) throw std::runtime_error("Cannot read Metal shader: " + shader.string());
  NSError* error = nil;
  id<MTLLibrary> library = [device newLibraryWithSource:shader_source
                                               options:nil error:&error];
  if (!library) {
    throw std::runtime_error("Metal shader compilation failed: " +
                             std::string([[error description] UTF8String]));
  }
  id<MTLFunction> function = [library newFunctionWithName:@"gray_scott_step"];
  id<MTLComputePipelineState> pipeline =
      [device newComputePipelineStateWithFunction:function error:&error];
  if (!pipeline) {
    throw std::runtime_error("Metal pipeline creation failed: " +
                             std::string([[error description] UTF8String]));
  }
  const NSUInteger length = initial.size() * sizeof(Cell);
  id<MTLBuffer> buffer_a = [device newBufferWithBytes:initial.data()
                                              length:length options:MTLResourceStorageModeShared];
  id<MTLBuffer> buffer_b = [device newBufferWithLength:length
                                              options:MTLResourceStorageModeShared];
  if (!buffer_a || !buffer_b) throw std::runtime_error("Metal buffer allocation failed");

  const MTLSize grid = MTLSizeMake(p.width, p.height, 1);
  const MTLSize group = MTLSizeMake(16, 16, 1);
  for (uint32_t step = 1; step <= steps; ++step) {
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:buffer_a offset:0 atIndex:0];
    [encoder setBuffer:buffer_b offset:0 atIndex:1];
    [encoder setBytes:&p length:sizeof(p) atIndex:2];
    [encoder dispatchThreads:grid threadsPerThreadgroup:group];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
      throw std::runtime_error("Metal command failed: " +
                               std::string([[command.error description] UTF8String]));
    }
    std::swap(buffer_a, buffer_b);
    if (metrics && (step % sample_every == 0 || step == steps)) {
      const Cell* data = static_cast<const Cell*>(buffer_a.contents);
      std::vector<Cell> snapshot(data, data + initial.size());
      metrics->push_back(Measure(snapshot, step));
    }
  }
  const Cell* data = static_cast<const Cell*>(buffer_a.contents);
  return std::vector<Cell>(data, data + initial.size());
}

void WritePng(const std::vector<Cell>& cells, uint32_t width, uint32_t height,
              const std::filesystem::path& path) {
  std::vector<uint8_t> pixels(cells.size() * 4);
  for (size_t i = 0; i < cells.size(); ++i) {
    const float value = std::clamp(cells[i].v * 2.5f, 0.0f, 1.0f);
    const float glow = std::sqrt(value);
    pixels[4 * i] = static_cast<uint8_t>(12 + 237 * glow);
    pixels[4 * i + 1] = static_cast<uint8_t>(18 + 176 * value);
    pixels[4 * i + 2] = static_cast<uint8_t>(40 + 123 * (1.0f - value));
    pixels[4 * i + 3] = 255;
  }
  CGDataProviderRef provider = CGDataProviderCreateWithData(
      nullptr, pixels.data(), pixels.size(), nullptr);
  CGColorSpaceRef color_space = CGColorSpaceCreateDeviceRGB();
  CGImageRef image = CGImageCreate(width, height, 8, 32, width * 4, color_space,
                                   kCGImageAlphaLast, provider, nullptr, false,
                                   kCGRenderingIntentDefault);
  NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
  CGImageDestinationRef destination = CGImageDestinationCreateWithURL(
      (__bridge CFURLRef)url, CFSTR("public.png"), 1, nullptr);
  if (!destination) throw std::runtime_error("Cannot create PNG: " + path.string());
  CGImageDestinationAddImage(destination, image, nullptr);
  const bool saved = CGImageDestinationFinalize(destination);
  CFRelease(destination);
  CGImageRelease(image);
  CGColorSpaceRelease(color_space);
  CGDataProviderRelease(provider);
  if (!saved) throw std::runtime_error("Cannot save PNG: " + path.string());
}

void WriteMetrics(const std::vector<Metrics>& metrics,
                  const std::filesystem::path& path) {
  std::ofstream file(path);
  if (!file) throw std::runtime_error("Cannot write metrics: " + path.string());
  file << "step,mean_v,max_v,active_fraction\n" << std::fixed
       << std::setprecision(8);
  for (const Metrics& row : metrics) {
    file << row.step << ',' << row.mean_v << ',' << row.max_v << ','
         << row.active_fraction << '\n';
  }
}

void Verify(const std::filesystem::path& shader) {
  Options options;
  options.width = 64;
  options.height = 64;
  options.patches = 4;
  const SimulationParameters parameters = ParametersFor(options);
  const std::vector<Cell> initial = MakeInitialState(options);
  const std::vector<Cell> cpu = RunCpu(initial, parameters, 20, 20, nullptr);
  const std::vector<Cell> gpu = RunGpu(initial, parameters, 20, 20,
                                      shader, nullptr, nullptr);
  float maximum_error = 0.0f;
  for (size_t i = 0; i < cpu.size(); ++i) {
    maximum_error = std::max(maximum_error, std::abs(cpu[i].u - gpu[i].u));
    maximum_error = std::max(maximum_error, std::abs(cpu[i].v - gpu[i].v));
  }
  std::cout << "Verification: CPU/GPU max absolute error after 20 steps = "
            << maximum_error << " (limit 0.0001)\n";
  if (maximum_error > 0.0001f) {
    throw std::runtime_error("GPU and CPU reference disagree");
  }
}

}  // namespace

int main(int argc, const char* argv[]) {
  @autoreleasepool {
    try {
      const Options options = ParseArguments(argc, argv);
      const std::filesystem::path executable =
          std::filesystem::canonical(argv[0]);
      const std::filesystem::path shader =
          executable.parent_path().parent_path() / "shaders/gray_scott.metal";
      const std::filesystem::path prefix(options.output);
      if (prefix.empty()) throw std::invalid_argument("--output cannot be empty");
      if (!prefix.parent_path().empty()) {
        std::filesystem::create_directories(prefix.parent_path());
      }
      const SimulationParameters parameters = ParametersFor(options);
      const std::vector<Cell> initial = MakeInitialState(options);
      WritePng(initial, options.width, options.height,
               prefix.string() + "_initial.png");
      if (options.verify) Verify(shader);
      std::vector<Metrics> metrics = {Measure(initial, 0)};
      std::string device_name = "CPU reference";
      const auto start = std::chrono::steady_clock::now();
      std::vector<Cell> final;
      if (options.backend == "gpu") {
        final = RunGpu(initial, parameters, options.steps, options.sample_every,
                       shader, &metrics, &device_name);
      } else {
        final = RunCpu(initial, parameters, options.steps, options.sample_every,
                       &metrics);
      }
      const double seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - start).count();
      WritePng(final, options.width, options.height,
               prefix.string() + "_final.png");
      WriteMetrics(metrics, prefix.string() + "_metrics.csv");
      std::cout << "Backend: " << options.backend << "\n"
                << "Device: " << device_name << "\n"
                << "Preset: " << options.preset << " (feed=" << parameters.feed
                << ", kill=" << parameters.kill << ")\n"
                << "Image: " << options.width << " x " << options.height << "\n"
                << "Steps: " << options.steps << "\n"
                << "Seed: " << options.seed << ", patches: " << options.patches << "\n"
                << "Simulation seconds: " << std::fixed << std::setprecision(3)
                << seconds << "\n"
                << "Cell updates: " << static_cast<uint64_t>(options.width) *
                    options.height * options.steps << "\n"
                << "Final mean V: " << metrics.back().mean_v << "\n"
                << "Final active fraction: " << metrics.back().active_fraction << "\n"
                << "Artifacts prefix: " << prefix.string() << "\n";
      return 0;
    } catch (const std::exception& error) {
      std::cerr << "Error: " << error.what() << '\n';
      return 1;
    }
  }
}
