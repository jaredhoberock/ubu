#include <cassert>
#include <cstdint>
#include <span>
#include <ubu/ubu.hpp>
#include <vector>

template<class T>
using device_vector = std::vector<T, ubu::cuda::managed_allocator<T>>;

void test_coop_alloca()
{
#if defined(__CUDACC__)
  using namespace ubu;

  int block_size = 64;

  device_vector<std::int64_t> result(block_size, -1);
  std::span result_view(result.data(), result.size());

  // one byte, then one 64-bit integer per thread
  int block_workspace_size = dynamic_size_in_bytes_of_coop_alloca(sizeof(char)) + dynamic_size_in_bytes_of_coop_alloca(sizeof(std::int64_t) * block_size);

  cuda::device_executor ex;
  cuda::device_allocator<std::byte> alloc;
  cuda::event before = initial_happening(ex);

  cuda::event after = bulk_execute_with_workspace_after(ex, alloc, before, ubu::int2(block_size, 1), ubu::int2(block_workspace_size, 0), [=](ubu::int2 coord, auto ws)
  {
    basic_cooperator block(coord.x, block_size, get_local_workspace(ws));

    uninitialized_coop_array<char, decltype(block)> narrow(block, 1);
    uninitialized_coop_array<std::int64_t, decltype(block)> wide(block, block_size);

    // each thread writes a value that needs all 64 bits
    wide[id(block)] = (std::int64_t(1) << 40) + id(block);

    synchronize(block);

    // each thread reads its neighbor's value
    result_view[id(block)] = wide[(id(block) + 1) % block_size];
  });

  wait(after);

  for(int i = 0; i < block_size; ++i)
  {
    assert((std::int64_t(1) << 40) + (i + 1) % block_size == result[i]);
  }
#endif
}

