// SPDX-License-Identifier: Apache-2.0
#pragma once

// Torch isolates SDK CUB in CUB_WRAPPED_NAMESPACE. Keep that isolation while
// allowing upstream and plugin HGGC kernels to spell cub:: as usual.
#include <cub/util_namespace.cuh>
#if defined(SAIL_CUB_NS_QUALIFIER)
// The CUDA-free SDK exposes CCCL under sail::, while the generated
// kernels and torch headers refer to the traditional global namespaces.
#if SAIL_CUB_VERSION >= 300000
#include <hggc/functional>
#include <hggc/std/functional>
#endif
namespace sail {
namespace thrust {}
namespace cooperative_groups {}
}  // namespace sail
namespace thrust = ::sail::thrust;
namespace cooperative_groups = ::sail::cooperative_groups;
namespace cub {
using namespace SAIL_CUB_NS_QUALIFIER;
#if SAIL_CUB_VERSION >= 300000
// cub_helpers.h selects the pre-CCCL operator names without CUB_VERSION.
using Sum = ::hggc::std::plus<>;
using Max = ::hggc::maximum<>;
#endif
}  // namespace cub
#elif defined(CUB_WRAPPED_NAMESPACE)
namespace cub = CUB_NS_QUALIFIER;
#endif
