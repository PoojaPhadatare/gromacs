/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 2026- The GROMACS Authors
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

/*! \internal \file
 * \brief Fixed-point formats used to accumulate GPU nonbonded forces and energies.
 *
 * \ingroup module_nbnxm
 */

#ifndef GMX_NBNXM_CUDA_NBNXM_CUDA_FIXED_POINT_H
#define GMX_NBNXM_CUDA_NBNXM_CUDA_FIXED_POINT_H

namespace gmx
{

//! Scale factor 2^32: 32 fractional bits, resolution about 2.3e-10 kJ/mol/nm
constexpr float c_nbForceToFixed = 4294967296.0F;
//! Inverse of \ref c_nbForceToFixed
constexpr float c_nbFixedToForce = 1.0F / c_nbForceToFixed;
/*! \brief Contributions with a magnitude of 2^24 or more are not converted.
 *
 * The sum is held in a signed 64-bit integer, about +-2^31 in force units.
 * It can only wrap around, without any warning, if more than 128 contributions
 * of the same sign and close to this limit act on one atom component.
 * Contributions at or above the limit are summed in float, in arbitrary order.
 */
constexpr float c_nbForceFixedLimit = 16777216.0F;

/*! \brief Scale factor 2^24 for shift forces, energies and dV/dlambda.
 *
 * These are sums over many atoms, so they get more range than atom forces:
 * about +-5.5e11, with a resolution of about 6e-8.
 */
constexpr float c_nbSumToFixed = 16777216.0F;
//! Inverse of \ref c_nbSumToFixed
constexpr float c_nbFixedToSum = 1.0F / c_nbSumToFixed;
/*! \brief Contributions to sums with a magnitude of 2^32 or more are not converted.
 *
 * The 64-bit sum can only wrap around if more than 128 contributions of the
 * same sign and close to this limit are added to one value.
 */
constexpr float c_nbSumFixedLimit = 4294967296.0F;

} // namespace gmx

#endif
