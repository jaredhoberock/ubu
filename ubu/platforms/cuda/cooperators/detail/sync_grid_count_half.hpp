#pragma once

#include "../../../../detail/prologue.hpp"

#include "../../../../detail/atomic.hpp"
#include "sync_grid.hpp"
#include <atomic>
#include <nv/target>
#include <type_traits>

namespace ubu::cuda::detail
{

// stores desired to *ptr and returns true if *ptr equals expected; otherwise returns false
// on a device, the exchange is atomic across the GPU
inline bool compare_exchange(uint32_t* ptr, uint32_t expected, uint32_t desired)
{
  if UBU_TARGET(ubu::detail::is_device())
  {
    uint32_t old;
    asm volatile("atom.cas.acq_rel.gpu.b32 %0,[%1],%2,%3;" : "=r"(old) : "l"(ptr), "r"(expected), "r"(desired) : "memory");
    return old == expected;
  }
  else
  {
    return std::atomic_ref(*ptr).compare_exchange_weak(expected, desired);
  }
}

// adds value to *ptr and returns the value *ptr held before
// on a device, the addition is atomic across the GPU
inline uint32_t fetch_add(uint32_t* ptr, uint32_t value)
{
  if UBU_TARGET(ubu::detail::is_device())
  {
    uint32_t old;
    asm volatile("atom.add.acq_rel.gpu.u32 %0,[%1],%2;" : "=r"(old) : "l"(ptr), "r"(value) : "memory");
    return old;
  }
  else
  {
    return std::atomic_ref(*ptr).fetch_add(value, std::memory_order_acq_rel);
  }
}

inline uint32_t fetch_add_to_lower_half(uint32_t* number_ptr, uint16_t value)
{
  uint32_t expected;
  uint32_t desired;

  do
  {
    expected = ubu::detail::load_acquire(number_ptr);
    // XXX circle emits an LLVM ERROR : cannot select on this alternative to the above:
    //expected = number.load();

    uint16_t lower_half = expected & 0x0000FFFF;
    lower_half += value;
    desired = (expected & 0xFFFF0000) | lower_half;
  }
  while(not compare_exchange(number_ptr, expected, desired));

  return expected;
}

inline uint16_t arrive_and_wait_and_sum(uint16_t value, uint32_t num_expected_threads, uint32_t* counter_and_generation_ptr, uint32_t* accumulator_ptr, uint16_t accumulator_reset_value = 0)
{
  using namespace ubu::detail;

  const uint32_t generation_bit = 1 << 31;
  const uint32_t counter_mask = generation_bit - 1;

  // add our value to the accumulator
  fetch_add_to_lower_half(accumulator_ptr, value);

  // increment the thread counter
  uint32_t old_counter_and_generation = fetch_add(counter_and_generation_ptr, 1);
  bool generation = (old_counter_and_generation & generation_bit) != 0;
  uint32_t old_counter = old_counter_and_generation & counter_mask;

  if(old_counter + 1 == num_expected_threads)
  {
    // the final thread resets state

    // reset the accumulator by moving the lower bits to the high bits
    uint32_t accumulator_value = load_acquire(accumulator_ptr);
    store_relaxed(accumulator_ptr, (accumulator_value << 16) | accumulator_reset_value);

    // reset the counter for the next generation
    store_release(counter_and_generation_ptr, generation ? 0 : generation_bit);
  } 
  else
  {
    // all other threads wait for the generation to change
    while((load_acquire(counter_and_generation_ptr) & generation_bit) >> 31 == generation);
  }

  // return the result stored in the high bits of the accumulator
  return (load_acquire(accumulator_ptr) >> 16) - accumulator_reset_value;
}

inline std::uint16_t arrive_and_wait_and_sum(std::uint16_t value)
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (
    const uint32_t num_expected_blocks = gridDim.x * gridDim.y * gridDim.z;

    std::uint32_t* counter_and_generation_ptr = ubu::cuda::detail::cooperative_kernel_barrier_counter_ptr();
    std::uint32_t* accumulator_ptr = counter_and_generation_ptr - 1;

    // cudaLaunchCooperativeKernel initializes the value at grid_workspace->size to 16
    std::uint16_t initial_accumulator_value = 16;

    return arrive_and_wait_and_sum(value, num_expected_blocks, counter_and_generation_ptr, accumulator_ptr, initial_accumulator_value);
  ), (
    assert(false);
    return 0;
  ))
}

inline std::uint16_t sync_grid_count_half(bool predicate)
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (
    std::uint16_t block_count = __syncthreads_count(predicate);

    __shared__ std::uint16_t result;
    if(threadIdx.x == 0)
    {
      result = arrive_and_wait_and_sum(block_count);
    }
    __syncthreads();

    return result;
  ), (
    assert(false);
    return 0;
  ))
}


} // end ubu::cuda::detail

#include "../../../../detail/epilogue.hpp"

