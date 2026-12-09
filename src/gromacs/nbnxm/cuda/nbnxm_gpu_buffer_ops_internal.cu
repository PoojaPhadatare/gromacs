/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 2012- The GROMACS Authors
 * and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
 * Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
 *
 * GROMACS is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License
 * as published by the Free Software Foundation; either version 2.1
 * of the License, or (at your option) any later version.
 *
 * GROMACS is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with GROMACS; if not, see
 * https://www.gnu.org/licenses, or write to the Free Software Foundation,
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
 *
 * If you want to redistribute modifications to GROMACS, please
 * consider that scientific software is very special. Version
 * control is crucial - bugs must be traceable. We will be happy to
 * consider code for inclusion in the official distribution, but
 * derived work must not be called official GROMACS. Details are found
 * in the README & COPYING files - if they are missing, get the
 * official version at https://www.gromacs.org.
 *
 * To help us fund GROMACS development, we humbly ask that you cite
 * the research papers on the package. Check out https://www.gromacs.org.
 */
/*! \file
 *  \brief Define CUDA kernel (and its wrapper) for transforming position coordinates from rvec to nbnxm layout.
 *
 *  \author Alan Gray <alang@nvidia.com>
 *  \author Jon Vincent <jvincent@nvidia.com>
 *  \author Szilard Pall <pall.szilard@gmail.com>
 */

#include "gmxpre.h"

#include "gromacs/nbnxm/nbnxm_gpu_buffer_ops_internal.h"

#include "gromacs/gpu_utils/typecasts_cuda_hip.h"
#include "gromacs/gpu_utils/vectype_ops_cuda.h"
#include "gromacs/nbnxm/cuda/nbnxm_cuda_types.h"
#include "gromacs/nbnxm/grid.h"
#include "gromacs/pbcutil/ishift.h"

#include "nbnxm_cuda_fixed_point.h"

namespace gmx
{

/*! \brief CUDA kernel for transforming position coordinates from rvec to nbnxm layout.
 *
 * Processes cells from multiple grids in a single kernel launch.
 * blockIdx.x covers atoms within a cell, blockIdx.y maps to a global
 * cell index across all grids. The grid membership of each cell is
 * determined using \p gridParams: columnsPrefix[] holds the prefix sum
 * of per-grid cell counts and binOffset[] the starting bin for each
 * grid.
 *
 * \param[in]     gridBegin           Index of first grid in gridset.
 * \param[in]     numCellsMax         Max cells per grid (stride for per-grid arrays).
 * \param[in]     numAtomsPerBin      Number of atoms per bin (same for all grids).
 * \param[in]     gridParams          Per-grid parameters (prefix sums and bin offsets).
 * \param[out]    gm_xq               Coordinates buffer in nbnxm layout.
 * \param[in]     gm_x                Coordinates buffer.
 * \param[in]     gm_atomIndex        Atom index mapping.
 * \param[in]     gm_numAtomsPerCell Array of number of atoms per cell (all grids, stride numCellsMax).
 * \param[in]     gm_cellToBin       Array of bin indices per cell (all grids, stride numCellsMax).
 */
static __global__ void nbnxm_gpu_x_to_nbat_x_kernel(int                  gridBegin,
                                                    int                  numCellsMax,
                                                    int                  numAtomsPerBin,
                                                    FusedXToXqGridParams gridParams,
                                                    float4* __restrict__ gm_xq,
                                                    const float3* __restrict__ gm_x,
                                                    const int* __restrict__ gm_atomIndex,
                                                    const int* __restrict__ gm_numAtomsPerCell,
                                                    const int* __restrict__ gm_cellToBin)
{
    const int globalCell = blockIdx.y;

    // Start assuming the cell belongs to grid 0, using constant [0] indices.
    int localCell = globalCell;
    int gridIdx   = gridBegin;
    int binOffset = gridParams.binOffset[0];

    // Last-write-wins scan over strictly increasing columnsPrefix[]: the highest matching g is
    // the correct grid. Full unrolling with constant indices is required to avoid local memory
    // spills; unused entries use INT_MAX sentinels so they never match.
#pragma unroll
    for (int g = 1; g < c_maxGridsPerKernelLaunch; g++)
    {
        if (globalCell >= gridParams.columnsPrefix[g])
        {
            localCell = globalCell - gridParams.columnsPrefix[g];
            gridIdx   = g + gridBegin;
            binOffset = gridParams.binOffset[g];
        }
    }

    // Access per-grid device arrays using numCellsMax stride
    const int cellDataOffset = numCellsMax * gridIdx + localCell;
    const int numAtoms       = gm_numAtomsPerCell[cellDataOffset];
    const int offset         = (binOffset + gm_cellToBin[cellDataOffset]) * numAtomsPerBin;

    const int threadIndex = blockIdx.x * blockDim.x + threadIdx.x;

    // Destination address where x should be stored in nbnxm layout. We use this cast here to
    // save only x, y and z components, not touching the w (q) component, which is pre-defined.
    float3* gm_xqDest = reinterpret_cast<float3*>(&gm_xq[threadIndex + offset]);

    // Perform layout conversion of each element.
    if (threadIndex < numAtoms)
    {
        *gm_xqDest = gm_x[gm_atomIndex[threadIndex + offset]];
    }
}


//! Number of CUDA threads in a block
// TODO Optimize this through experimentation
constexpr static int c_bufOpsThreadsPerBlock = 128;

void launchNbnxmKernelTransformXToXq(const FusedXToXqLaunchParams& launchParams,
                                     NbnxmGpu*                     nb,
                                     DeviceBuffer<Float3>          d_x,
                                     const DeviceStream&           deviceStream)
{
    KernelLaunchConfig config;
    config.blockSize[0] = c_bufOpsThreadsPerBlock;
    config.blockSize[1] = 1;
    config.blockSize[2] = 1;
    config.gridSize[0] = gmx::divideRoundUp(launchParams.maxNumAtomsPerCell, c_bufOpsThreadsPerBlock);
    config.gridSize[1] = launchParams.totalNumCells;
    config.gridSize[2] = 1;
    GMX_ASSERT(config.gridSize[0] > 0, "Can not have empty grid, caller should skip empty grids");
    config.sharedMemorySize = 0;

    auto        kernelFn          = nbnxm_gpu_x_to_nbat_x_kernel;
    float3*     d_xFloat3         = asFloat3(d_x);
    float4*     d_xq              = nb->atdat->xq;
    const int*  d_atomIndices     = nb->atomIndices;
    const int*  d_numAtomsPerCell = nb->numAtomsPerCell;
    const int*  d_cellToBin       = nb->cellToBin;
    const auto& gridParams        = launchParams.gridParams;
    const int   numAtomsPerBin    = launchParams.numAtomsPerBin;
    const int   gridBegin         = launchParams.gridBegin;
    const int   numCellsMaxInt    = launchParams.numCellsMax;
    const auto  kernelArgs        = prepareGpuKernelArguments(kernelFn,
                                                      config,
                                                      &gridBegin,
                                                      &numCellsMaxInt,
                                                      &numAtomsPerBin,
                                                      &gridParams,
                                                      &d_xq,
                                                      &d_xFloat3,
                                                      &d_atomIndices,
                                                      &d_numAtomsPerCell,
                                                      &d_cellToBin);
    launchGpuKernel(kernelFn, config, deviceStream, nullptr, "XbufferOps", kernelArgs);
}

#if GMX_GPU_FIXED_POINT_FORCES
/*! \brief Adds the fixed-point forces to the float forces for a range of atoms.
 *
 * Must run after the nonbonded kernels and before the forces are read.
 * The fallback path may already have added floats to \p f, so this adds to \p f.
 */
static __global__ void nbnxmFixedToFloatForcesKernel(const unsigned long long* __restrict__ fFixed,
                                                     float3* __restrict__ f,
                                                     const int atomStart,
                                                     const int numAtoms)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numAtoms)
    {
        const int atom = atomStart + i;
        // signed cast first: the unsigned sum is two's complement
        f[atom].x += static_cast<float>(static_cast<long long>(fFixed[3 * atom + 0])) * c_nbFixedToForce;
        f[atom].y += static_cast<float>(static_cast<long long>(fFixed[3 * atom + 1])) * c_nbFixedToForce;
        f[atom].z += static_cast<float>(static_cast<long long>(fFixed[3 * atom + 2])) * c_nbFixedToForce;
    }
}

void launchNbnxmKernelFixedToFloatForces(NbnxmGpu* nb, int atomStart, int numAtoms, const DeviceStream& deviceStream)
{
    if (numAtoms <= 0)
    {
        return;
    }

    KernelLaunchConfig config;
    config.blockSize[0]     = c_bufOpsThreadsPerBlock;
    config.blockSize[1]     = 1;
    config.blockSize[2]     = 1;
    config.gridSize[0]      = gmx::divideRoundUp(numAtoms, c_bufOpsThreadsPerBlock);
    config.gridSize[1]      = 1;
    config.gridSize[2]      = 1;
    config.sharedMemorySize = 0;

    auto                      kernelFn = nbnxmFixedToFloatForcesKernel;
    const unsigned long long* d_fFixed = nb->atdat->fFixed;
    float3*                   d_f      = asFloat3(nb->atdat->f);
    const auto                kernelArgs =
            prepareGpuKernelArguments(kernelFn, config, &d_fFixed, &d_f, &atomStart, &numAtoms);
    launchGpuKernel(kernelFn, config, deviceStream, nullptr, "FixedToFloatForces", kernelArgs);
}

/*! \brief CUDA kernel adding fixed-point sums into float values and resetting the sums.
 *
 * Fixed-point value \p i is added to float value \p i, then reset to zero,
 * so each contribution is converted exactly once.
 */
static __global__ void nbnxmFixedToFloatSumsKernel(unsigned long long* __restrict__ gm_fixed,
                                                   float* __restrict__ gm_value,
                                                   int numValues)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numValues)
    {
        // signed cast first: the unsigned sum is two's complement
        gm_value[i] += static_cast<float>(static_cast<long long>(gm_fixed[i])) * c_nbFixedToSum;
        gm_fixed[i] = 0;
    }
}

//! Launch \ref nbnxmFixedToFloatSumsKernel
static void launchFixedToFloatSums(unsigned long long* d_fixed,
                                   float*              d_value,
                                   int                 numValues,
                                   const DeviceStream& deviceStream)
{
    KernelLaunchConfig config;
    config.blockSize[0]     = c_bufOpsThreadsPerBlock;
    config.blockSize[1]     = 1;
    config.blockSize[2]     = 1;
    config.gridSize[0]      = gmx::divideRoundUp(numValues, c_bufOpsThreadsPerBlock);
    config.gridSize[1]      = 1;
    config.gridSize[2]      = 1;
    config.sharedMemorySize = 0;
    auto kernelFn           = nbnxmFixedToFloatSumsKernel;
    const auto kernelArgs = prepareGpuKernelArguments(kernelFn, config, &d_fixed, &d_value, &numValues);
    launchGpuKernel(kernelFn, config, deviceStream, nullptr, "FixedToFloatSums", kernelArgs);
}

void launchNbnxmKernelFixedToFloatSums(NbnxmGpu*           nb,
                                       bool                convertShiftForces,
                                       bool                convertEnergies,
                                       int                 numForeignLambdas,
                                       const DeviceStream& deviceStream)
{
    NBAtomDataGpu* atdat = nb->atdat;
    if (convertShiftForces)
    {
        launchFixedToFloatSums(
                atdat->fShiftFixed, reinterpret_cast<float*>(atdat->fShift), 3 * c_numShiftVectors, deviceStream);
    }
    if (convertEnergies)
    {
        launchFixedToFloatSums(atdat->eLJFixed, atdat->eLJ, 1, deviceStream);
        launchFixedToFloatSums(atdat->eElecFixed, atdat->eElec, 1, deviceStream);
        launchFixedToFloatSums(atdat->dvdlLJFixed, atdat->dvdlLJ, 1, deviceStream);
        launchFixedToFloatSums(atdat->dvdlElecFixed, atdat->dvdlElec, 1, deviceStream);
    }
    if (numForeignLambdas > 0)
    {
        launchFixedToFloatSums(atdat->eLJForeignFixed, atdat->eLJForeign, numForeignLambdas, deviceStream);
        launchFixedToFloatSums(
                atdat->eElecForeignFixed, atdat->eElecForeign, numForeignLambdas, deviceStream);
        launchFixedToFloatSums(
                atdat->dvdlLJForeignFixed, atdat->dvdlLJForeign, numForeignLambdas, deviceStream);
        launchFixedToFloatSums(
                atdat->dvdlElecForeignFixed, atdat->dvdlElecForeign, numForeignLambdas, deviceStream);
    }
}
#endif

} // namespace gmx
