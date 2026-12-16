/*=========================================================================
 *
 *  Copyright UMC Utrecht and contributors
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *        http://www.apache.org/licenses/LICENSE-2.0.txt
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 *
 *=========================================================================*/
#ifndef itkComputeJacobianTerms_hxx
#define itkComputeJacobianTerms_hxx

#include "itkComputeJacobianTerms.h"

#include <vnl/vnl_math.h>
#include <vnl/vnl_fastops.h>
#include <vnl/vnl_diag_matrix.h>
#include <vnl/vnl_sparse_matrix.h>

#include <itkMultiThreaderBase.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <functional> // For greater_equal.
#include <limits>
#include <numeric> // For iota.
#include <vector>

namespace itk
{

/**
 * ************************* Compute ************************
 */

template <typename TFixedImage, typename TTransform>
auto
ComputeJacobianTerms<TFixedImage, TTransform>::Compute() const -> Terms
{
  /** This function computes four terms needed for the automatic parameter
   * estimation. The equation number refers to the IJCV paper.
   * Term 1: TrC, which is the trace of the covariance matrix, needed in (34):
   *    C = 1/n \sum_{i=1}^n J_i^T J_i    (25)
   *    with n the number of samples, J_i the Jacobian of the i-th sample.
   * Term 2: TrCC, which is the Frobenius norm of C, needed in (60):
   *    ||C||_F^2 = trace( C^T C )
   * To compute equations (47) and (54) we need the four sub-terms:
   *    A: trace( J_j C J_j^T )  in (47)
   *    B: || J_j C J_j^T ||_F   in (47)
   *    C: || J_j ||_F^2         in (54)
   *    D: || J_j J_j^T ||_F     in (54)
   * Term 3: maxJJ, see (47)
   * Term 4: maxJCJ, see (54)
   */

  using FixedImagePointType = typename TFixedImage::PointType;
  using JacobianType = typename TTransform::JacobianType;
  using NumberOfParametersType = typename TTransform::NumberOfParametersType;
  using NonZeroJacobianIndicesType = typename TTransform::NonZeroJacobianIndicesType;

  /** Get samples. */
  const std::vector<ImageSampleType> samples = SampleFixedImageForJacobianTerms();
  const SizeValueType                nrofsamples = samples.size();
  const auto                         n = static_cast<double>(nrofsamples);

  /** Get the number of parameters. */
  const auto numberOfParameters = static_cast<unsigned int>(m_Transform->GetNumberOfParameters());

  static constexpr unsigned int outdim{ TTransform::OutputSpaceDimension };

  /** Variables for nonzerojacobian indices and the Jacobian. */
  const NumberOfParametersType sizejacind = m_Transform->GetNumberOfNonZeroJacobianIndices();
  NonZeroJacobianIndicesType   jacind(sizejacind);

  assert((sizejacind > 0) && (jacind.front() == 0));

  /** The rows of a Jacobian in which each of its columns is not zero, one bit a row. Two columns that share
   * no row give J'J a zero, and J C J' nothing: those of a B-spline share a row one time in three.
   */
  static_assert(outdim <= std::numeric_limits<unsigned int>::digits);
  const auto findRowsOfColumns = [](const JacobianType & jacobian, std::vector<unsigned int> & rowsOfColumn) {
    for (unsigned int c = 0; c < rowsOfColumn.size(); ++c)
    {
      unsigned int rows = 0;
      for (unsigned int k = 0; k < outdim; ++k)
      {
        rows |= static_cast<unsigned int>(jacobian[k][c] != 0.0) << k;
      }
      rowsOfColumn[c] = rows;
    }
  };
  /** The row of a column that is not zero in one row only; outdim otherwise. */
  const auto singleRow = [](const unsigned int rows) {
    unsigned int k = 0;
    while (k < outdim && rows != (1u << k))
    {
      ++k;
    }
    return k;
  };

  using FreqPairType = std::pair<unsigned int, unsigned int>;
  std::vector<FreqPairType> difHist2;

  {
    /** `difHist` is a histogram of absolute parameterNrDifferences that
     * occur in the nonzerojacobianindex vectors.
     * `difHist2` is another way of storing the histogram, as a vector
     * of pairs. pair.first = Frequency, pair.second = parameterNrDifference.
     * This is useful for sorting.
     */
    std::vector<unsigned int> difHist(numberOfParameters);

    /** Try to guess the band structure of the covariance matrix.
     * A 'band' is a series of elements cov(p,q) with constant q-p.
     * In the loop below, on a few positions in the image the Jacobian
     * is computed. The nonzerojacobianindices are inspected to figure out
     * which values of q-p occur often. This is done by making a histogram.
     * The histogram is then sorted and the most occurring bands
     * are determined. The covariance elements in these bands will not
     * be stored in the sparse matrix structure 'cov', but in the band
     * matrix 'bandcov', which is much faster.
     * Only after the bandcov and cov have been filled (by looping over
     * all Jacobian measurements in the sample container, the bandcov
     * matrix is injected in the cov matrix, for easy further calculations,
     * and the bandcov matrix is deleted.
     */
    unsigned int              onezero = 0;
    std::vector<unsigned int> rowsOfColumn(sizejacind);
    /** A B-spline transform writes the nonzero blocks of its Jacobian only: the others are zero from here. */
    JacobianType jacj(outdim, sizejacind, 0.0);
    for (unsigned int s = 0; s < m_NumberOfBandStructureSamples; ++s)
    {
      /** Semi-randomly get some samples from the sample container. */
      const unsigned int samplenr = (s + 1) * nrofsamples / (m_NumberOfBandStructureSamples + 2 + onezero);
      onezero = 1 - onezero; // introduces semi-randomness

      /** Read fixed coordinates and get Jacobian J_j. */
      const FixedImagePointType & point = samples[samplenr].m_ImageCoordinates;
      m_Transform->GetJacobian(point, jacj, jacind);

      /** Skip invalid Jacobians in the beginning, if any. */
      if (sizejacind > 1 && jacind[0] == jacind[1])
      {
        continue;
      }

      /** Fill the histogram of parameter nr differences, of the elements of J'J that are not zero. */
      findRowsOfColumns(jacj, rowsOfColumn);
      for (unsigned int i = 0; i < sizejacind; ++i)
      {
        const int jacindi = static_cast<int>(jacind[i]);
        for (unsigned int j = i; j < sizejacind; ++j)
        {
          if (rowsOfColumn[i] & rowsOfColumn[j])
          {
            const int jacindj = static_cast<int>(jacind[j]);
            difHist[static_cast<unsigned int>(std::abs(jacindj - jacindi))]++;
          }
        }
      }
    }

    /** Copy the nonzero elements of the difHist to a vector pairs. */
    for (unsigned int p = 0; p < numberOfParameters; ++p)
    {
      const unsigned int freq = difHist[p];
      if (freq != 0)
      {
        difHist2.push_back(FreqPairType(freq, p));
      }
    }
  } // End of scope of difHist.

  /** Compute the number of bands. */
  const unsigned int bandcovsize = std::min(m_MaxBandCovSize, static_cast<unsigned int>(difHist2.size()));

  /** Maps parameterNrDifference (q-p) to colnr in bandcov. */
  std::vector<unsigned int> bandcovMap(numberOfParameters, bandcovsize);
  /** Maps colnr in bandcov to parameterNrDifference (q-p). */
  std::vector<unsigned int> bandcovMap2(bandcovsize, numberOfParameters);

  /** Sort the difHist2 based on the frequencies. */
  std::sort(difHist2.begin(), difHist2.end());

  /** Determine the bands that are expected to be most dominant. */
  auto difHist2It = difHist2.end();
  for (unsigned int b = 0; b < bandcovsize; ++b)
  {
    --difHist2It;
    bandcovMap[difHist2It->second] = b;
    bandcovMap2[b] = difHist2It->second;
  }

  using CovarianceValueType = double;
  using CovarianceMatrixType = vnl_matrix<CovarianceValueType>;
  using DiagCovarianceMatrixType = vnl_diag_matrix<CovarianceValueType>;

  /** Initialize covariance matrix. Sparse, diagonal, and band form. */
  vnl_sparse_matrix<CovarianceValueType> cov(numberOfParameters, numberOfParameters);
  DiagCovarianceMatrixType               diagcov(numberOfParameters, 0.0);

  /** Initialize band matrix. */
  CovarianceMatrixType bandcov(numberOfParameters, bandcovsize, 0.0);

  /** Whether an element of the covariance matrix lies outside the bands. Otherwise the matrix stays in its
   * bands, where an element is read at once: the sparse matrix, of which a row is walked to find the
   * elements of a sample, is neither built nor read.
   */
  std::atomic<bool> outsideBands{ false };

  {

    /**
     *    TERM 1
     *
     * Loop over image and compute Jacobian.
     * Compute C = 1/n \sum_i J_i^T J_i
     * Possibly apply scaling afterwards.
     *
     * An element of C is the sum of what the samples give it, taken in their order. The rows of C
     * are shared out between the threads, a range of them each: a thread walks all the samples, in order,
     * and sums the rows that are its own, so that an element is summed as it is on one thread. A sample
     * that is zero in the range of a thread costs it a Jacobian.
     */
    const auto          threader = MultiThreaderBase::New();
    const SizeValueType numberOfOwners =
      std::min<SizeValueType>(threader->GetMaximumNumberOfThreads(), numberOfParameters);
    threader->ParallelizeArray(
      0,
      numberOfOwners,
      [&](const SizeValueType owner) {
        JacobianType               jacj(outdim, sizejacind, 0.0);
        NonZeroJacobianIndicesType nzji(sizejacind);
        /** The indices of no sample: the first sample starts a sum. */
        NonZeroJacobianIndicesType prevjacind(sizejacind, numberOfParameters);

        /** J'J of the samples in a row that have the same nonzero Jacobian indices: the rows of this thread. */
        CovarianceMatrixType jactjac(sizejacind, sizejacind, 0.0);

        /** The parameters of this thread, [ firstOwn, endOwn [, and where they are among the nonzero Jacobian
         * indices.
         */
        const SizeValueType       firstOwn = owner * numberOfParameters / numberOfOwners;
        const SizeValueType       endOwn = (owner + 1) * numberOfParameters / numberOfOwners;
        std::vector<unsigned int> own;

        /** The columns of the Jacobian that share a nonzero row with a column, from the rows in which each
         * column is not zero (one bit a row): the other elements of J'J are zero. Each column of the
         * Jacobian of a B-spline has one nonzero row, which it shares with a third of the columns.
         */
        struct ColumnsSharingARow
        {
          std::vector<unsigned int> RowsOfColumn;
          std::vector<unsigned int> ColumnsOfRow[outdim];
          std::vector<unsigned int> AllColumns;
          std::vector<unsigned int> NoColumn;

          explicit ColumnsSharingARow(const unsigned int numberOfColumns)
            : RowsOfColumn(numberOfColumns)
            , AllColumns(numberOfColumns)
          {
            std::iota(AllColumns.begin(), AllColumns.end(), 0u);
          }

          /** To call when RowsOfColumn has changed. */
          void
          Update()
          {
            for (unsigned int k = 0; k < outdim; ++k)
            {
              ColumnsOfRow[k].clear();
              for (unsigned int c = 0; c < RowsOfColumn.size(); ++c)
              {
                if ((RowsOfColumn[c] >> k) & 1u)
                {
                  ColumnsOfRow[k].push_back(c);
                }
              }
            }
          }

          const std::vector<unsigned int> &
          operator[](const unsigned int column) const
          {
            const unsigned int rows = RowsOfColumn[column];
            if (rows & (rows - 1))
            {
              return AllColumns;
            }
            for (unsigned int k = 0; k < outdim; ++k)
            {
              if ((rows >> k) & 1u)
              {
                return ColumnsOfRow[k];
              }
            }
            return NoColumn;
          }
        };
        /** Of the sample, and of the samples of the sum. */
        ColumnsSharingARow sharing(sizejacind);
        ColumnsSharingARow sharingOfSum(sizejacind);

        /** Whether the nonzero Jacobian indices of the sum go up: the columns of the upper elements of a row
         * are then those from its own on, the first of which this returns.
         */
        bool       ascending = false;
        const auto firstUpperColumn = [&ascending](const std::vector<unsigned int> & columns, const unsigned int pi) {
          return ascending ? std::lower_bound(columns.begin(), columns.end(), pi) : columns.begin();
        };

        /** Update covariance matrix. */
        const auto updateCovariance = [&] {
          if (own.empty())
          {
            return;
          }
          sharingOfSum.Update();
          for (const unsigned int pi : own)
          {
            const unsigned int p = prevjacind[pi];
            const auto &       columns = sharingOfSum[pi];
            for (auto column = firstUpperColumn(columns, pi); column != columns.end(); ++column)
            {
              const unsigned int qi = *column;
              const unsigned int q = prevjacind[qi];
              if (q >= p)
              {
                const double tempval = jactjac[pi][qi] / n;
                jactjac[pi][qi] = 0.0;
                if (std::abs(tempval) > 1e-14)
                {
                  const unsigned int bandindex = bandcovMap[q - p];
                  if (bandindex < bandcovsize)
                  {
                    bandcov[p][bandindex] += tempval;
                  }
                  else
                  {
                    outsideBands = true;
                    cov(p, q) += tempval;
                  }
                }
              }
            } // qi
          } // pi
          std::fill(sharingOfSum.RowsOfColumn.begin(), sharingOfSum.RowsOfColumn.end(), 0u);
        };

        for (const auto & sample : samples)
        {
          /** Read fixed coordinates and get Jacobian J_j. */
          const FixedImagePointType & point = sample.m_ImageCoordinates;
          m_Transform->GetJacobian(point, jacj, nzji);

          /** Skip invalid Jacobians in the beginning, if any. */
          if (sizejacind > 1 && nzji[0] == nzji[1])
          {
            continue;
          }

          /** With the indices of the sample before, J_j^T J_j adds to the sum; with others, the sum goes
           * to the covariance matrix and starts again.
           */
          if (nzji != prevjacind)
          {
            updateCovariance();
            prevjacind = nzji;
            own.clear();
            for (unsigned int pi = 0; pi < sizejacind; ++pi)
            {
              if (firstOwn <= nzji[pi] && nzji[pi] < endOwn)
              {
                own.push_back(pi);
              }
            }
            ascending =
              !own.empty() && std::adjacent_find(nzji.begin(), nzji.end(), std::greater_equal<>()) == nzji.end();
          }
          if (own.empty())
          {
            continue;
          }
          findRowsOfColumns(jacj, sharing.RowsOfColumn);
          for (unsigned int c = 0; c < sizejacind; ++c)
          {
            sharingOfSum.RowsOfColumn[c] |= sharing.RowsOfColumn[c];
          }
          sharing.Update();
          for (const unsigned int pi : own)
          {
            double * const     row = jactjac[pi];
            const unsigned int onlyRow = singleRow(sharing.RowsOfColumn[pi]);
            const auto &       columns = sharing[pi];
            for (auto column = firstUpperColumn(columns, pi); column != columns.end(); ++column)
            {
              const unsigned int qi = *column;
              if (ascending || nzji[qi] >= nzji[pi])
              {
                /** An element of J_j^T J_j, summed over the rows of J_j as vnl_fastops sums it: the other
                 * terms of a column of one row are zero.
                 */
                double accum = 0;
                if (onlyRow < outdim)
                {
                  accum = jacj[onlyRow][pi] * jacj[onlyRow][qi];
                }
                else
                {
                  for (unsigned int k = 0; k < outdim; ++k)
                  {
                    accum += jacj[k][pi] * jacj[k][qi];
                  }
                }
                row[qi] += accum;
              }
            }
          }
        } // end iter loop: end computation of covariance matrix

        /** Update covariance matrix once again to include last jactjac updates. */
        updateCovariance();
      },
      nullptr);

    /** The elements the sparse matrix does not hold are zero in the bands; or the bands go to the sparse matrix. */
    threader->ParallelizeArray(
      0,
      numberOfParameters,
      [&](const SizeValueType p) {
        for (unsigned int b = 0; b < bandcovsize; ++b)
        {
          const double tempval = bandcov[p][b];
          if (!(std::abs(tempval) > 1e-14))
          {
            bandcov[p][b] = 0.0;
          }
          else if (outsideBands)
          {
            cov(p, p + bandcovMap2[b]) = tempval;
          }
        }
      },
      nullptr);
  }
  /** A matrix of no band has no row to read. */
  const bool banded = bandcovsize != 0 && !outsideBands;
  if (!banded)
  {
    bandcov.clear();
  }

  /** The bands, in the order of their columns in a row. */
  std::vector<unsigned int> bandsInOrder(bandcovsize);
  std::iota(bandsInOrder.begin(), bandsInOrder.end(), 0u);
  std::sort(bandsInOrder.begin(), bandsInOrder.end(), [&bandcovMap2](const unsigned int a, const unsigned int b) {
    return bandcovMap2[a] < bandcovMap2[b];
  });

  /** Apply scales. the use of m_Scales maybe something wrong. */
  if (m_UseScales && banded)
  {
    for (unsigned int p = 0; p < numberOfParameters; ++p)
    {
      for (unsigned int b = 0; b < bandcovsize; ++b)
      {
        if (const unsigned int q = p + bandcovMap2[b]; q < numberOfParameters)
        {
          bandcov[p][b] = bandcov[p][b] * (1.0 / m_Scales[p]) / m_Scales[q];
        }
      }
    }
  }
  else if (m_UseScales)
  {
    for (unsigned int p = 0; p < numberOfParameters; ++p)
    {
      cov.scale_row(p, 1.0 / m_Scales[p]);
    }
    /**  \todo: this might be faster with get_row instead of the iterator */
    cov.reset();
    while (cov.next())
    {
      const int col = cov.getcolumn();
      cov(cov.getrow(), col) /= m_Scales[col];
    }
  }

  /** Compute TrC = trace(C), and diagcov. */
  double TrC = 0.0;
  for (unsigned int p = 0; p < numberOfParameters; ++p)
  {
    // Do cov.get(p, p) instead of cov(p, p) to avoid creation of an entry that just has zero.
    const CovarianceValueType covpp = !banded                       ? cov.get(p, p)
                                      : bandcovMap[0] < bandcovsize ? bandcov[p][bandcovMap[0]]
                                                                    : 0.0;
    TrC += covpp;
    diagcov[p] = covpp;
  }

  /**
   *    TERM 2
   *
   * Compute TrCC = ||C||_F^2.
   */
  cov.reset();
  double TrCC = 0.0;
  while (cov.next())
  {
    TrCC += vnl_math::sqr(cov.value());
  }
  for (unsigned int p = 0; banded && p < numberOfParameters; ++p)
  {
    for (const unsigned int b : bandsInOrder)
    {
      TrCC += vnl_math::sqr(bandcov[p][b]);
    }
  }

  /** Symmetry: multiply by 2 and subtract sumsqr(diagcov). */
  TrCC *= 2.0;
  TrCC -= diagcov.diagonal().squared_magnitude();

  /**
   *    TERM 3 and 4
   *
   * Compute maxJJ and maxJCJ
   * \li maxJJ = max_j [ ||J_j||_F^2 + 2\sqrt{2} || J_j J_j^T ||_F ]
   * \li maxJCJ = max_j [ Tr( J_j C J_j^T ) + 2\sqrt{2} || J_j C J_j^T ||_F ]
   */
  const double sqrt2 = std::sqrt(2.0);

  /** A maximum does not depend on the order it is taken in: the samples are shared out between the
   * threads, each with its own workspace.
   */
  const auto          threader = MultiThreaderBase::New();
  const SizeValueType numberOfChunks = threader->GetNumberOfWorkUnits();
  std::vector<double> maxJJOfChunk(numberOfChunks, 0.0);
  std::vector<double> maxJCJOfChunk(numberOfChunks, 0.0);
  threader->ParallelizeArray(
    0,
    numberOfChunks,
    [&](const SizeValueType chunk) {
      JacobianType               jacj(outdim, sizejacind, 0.0);
      NonZeroJacobianIndicesType nzji(sizejacind);
      JacobianType               jacjjacj(outdim, outdim);
      JacobianType               jacjcov(outdim, sizejacind);
      DiagCovarianceMatrixType   diagcovsparse(sizejacind);
      JacobianType               jacjdiagcov(outdim, sizejacind);
      JacobianType               jacjdiagcovjacj(outdim, outdim);
      JacobianType               jacjcovjacj(outdim, outdim);
      /** Where each parameter is among the nonzero Jacobian indices of the sample; sizejacind elsewhere. */
      std::vector<SizeValueType> jacindExpanded(banded ? 0 : numberOfParameters, sizejacind);

      /** In the bands, the upper elements of the rows of a sample: the column and the band of each, a row after
       * the other, in the order of the parameters. They follow from the differences of the nonzero Jacobian
       * indices, which are those of the sample before for a B-spline.
       */
      struct BandedElement
      {
        unsigned int Column;
        unsigned int Band;
      };
      std::vector<BandedElement> bandedElements;
      std::vector<unsigned int>  firstBandedElement(sizejacind + 1, 0);
      NonZeroJacobianIndicesType bandedIndices;
      std::vector<unsigned int>  columnsInOrder(sizejacind);
      std::vector<unsigned int>  rowsOfColumn(sizejacind);
      double                     maxJJ = 0.0;
      double                     maxJCJ = 0.0;

      const SizeValueType begin = chunk * nrofsamples / numberOfChunks;
      const SizeValueType end = (chunk + 1) * nrofsamples / numberOfChunks;
      for (SizeValueType s = begin; s < end; ++s)
      {
        /** Read fixed coordinates and get Jacobian. */
        const FixedImagePointType & point = samples[s].m_ImageCoordinates;
        m_Transform->GetJacobian(point, jacj, nzji);

        /** Apply scales, if necessary. */
        if (m_UseScales)
        {
          for (unsigned int pi = 0; pi < sizejacind; ++pi)
          {
            const unsigned int p = nzji[pi];
            jacj.scale_column(pi, 1.0 / m_Scales[p]);
          }
        }

        /** Compute 1st part of JJ: ||J_j||_F^2. */
        double JJ_j = vnl_math::sqr(jacj.frobenius_norm());

        /** Compute 2nd part of JJ: 2\sqrt{2} || J_j J_j^T ||_F. */
        vnl_fastops::ABt(jacjjacj, jacj, jacj);
        JJ_j += 2.0 * sqrt2 * jacjjacj.frobenius_norm();

        /** Max_j [JJ_j]. */
        maxJJ = std::max(maxJJ, JJ_j);

        /** Compute JCJ_j. */
        double JCJ_j = 0.0;

        /** J_j C = jacjC. */
        jacjcov.Fill(0.0);

        /** Store the nonzero Jacobian indices in a different format
         * and create the sparse diagcov.
         */
        findRowsOfColumns(jacj, rowsOfColumn);
        for (unsigned int pi = 0; pi < sizejacind; ++pi)
        {
          const unsigned int p = nzji[pi];
          if (!banded)
          {
            jacindExpanded[p] = pi;
          }
          diagcovsparse[pi] = diagcov[p];
          rowsOfColumn[pi] = singleRow(rowsOfColumn[pi]);
        }

        /** Adds an element of the covariance matrix, of a column of the sample, to J_j C. */
        const auto addToJacjcov =
          [&](const unsigned int pi, const unsigned int qi, const CovarianceValueType covElement) {
            if (const unsigned int onlyRow = rowsOfColumn[qi]; onlyRow < outdim)
            {
              /** The other rows of this column are zero: they add nothing. */
              jacjcov[onlyRow][pi] += jacj[onlyRow][qi] * covElement;
            }
            else
            {
              for (unsigned int dx = 0; dx < outdim; ++dx)
              {
                jacjcov[dx][pi] += jacj[dx][qi] * covElement;
              } // dx
            }
          };

        if (banded)
        {
          const auto sameDifferences = [&] {
            for (unsigned int pi = 0; pi < sizejacind; ++pi)
            {
              if (nzji[pi] - nzji[0] != bandedIndices[pi] - bandedIndices[0])
              {
                return false;
              }
            }
            return true;
          };
          if (bandedIndices.empty() || !sameDifferences())
          {
            bandedIndices = nzji;
            std::iota(columnsInOrder.begin(), columnsInOrder.end(), 0u);
            std::stable_sort(columnsInOrder.begin(),
                             columnsInOrder.end(),
                             [&nzji](const unsigned int a, const unsigned int b) { return nzji[a] < nzji[b]; });
            bandedElements.clear();
            for (unsigned int pi = 0; pi < sizejacind; ++pi)
            {
              firstBandedElement[pi] = bandedElements.size();
              for (const unsigned int qi : columnsInOrder)
              {
                if (nzji[qi] >= nzji[pi])
                {
                  if (const unsigned int band = bandcovMap[nzji[qi] - nzji[pi]]; band < bandcovsize)
                  {
                    bandedElements.push_back({ qi, band });
                  }
                }
              }
            }
            firstBandedElement[sizejacind] = bandedElements.size();
          }
          for (unsigned int pi = 0; pi < sizejacind; ++pi)
          {
            const double * const covRow = bandcov[nzji[pi]];

            /** An element of J_j C is summed in a register while the columns that add to it have the same
             * single row, as those of a B-spline have: an addition does not wait for a store.
             */
            unsigned int        sumRow = outdim;
            CovarianceValueType sum = 0.0;
            for (unsigned int e = firstBandedElement[pi]; e < firstBandedElement[pi + 1]; ++e)
            {
              const unsigned int        qi = bandedElements[e].Column;
              const CovarianceValueType covElement = covRow[bandedElements[e].Band];
              const unsigned int        onlyRow = rowsOfColumn[qi];
              if (onlyRow != sumRow)
              {
                if (sumRow < outdim)
                {
                  jacjcov[sumRow][pi] = sum;
                }
                sumRow = onlyRow;
                if (onlyRow < outdim)
                {
                  sum = jacjcov[onlyRow][pi];
                }
              }
              if (onlyRow < outdim)
              {
                sum += jacj[onlyRow][qi] * covElement;
              }
              else
              {
                addToJacjcov(pi, qi, covElement);
              }
            }
            if (sumRow < outdim)
            {
              jacjcov[sumRow][pi] = sum;
            }
          }
        }

        /** We below calculate jacjC = J_j cov^T, but later we will correct
         * for this using:
         * J C J' = J (cov + cov' - diag(cov')) J'.
         * (NB: cov now still contains only the upper triangular part of C)
         */
        for (unsigned int pi = 0; !banded && pi < sizejacind; ++pi)
        {
          /** Loop over row of the sparse cov matrix. */
          for (const auto & covRowEntry : cov.get_row(nzji[pi]))
          {
            const unsigned int q = covRowEntry.first;
            const unsigned int qi = jacindExpanded[q];

            if (qi < sizejacind)
            {
              /** If found, update the jacjC matrix. */
              addToJacjcov(pi, qi, covRowEntry.second);
            } // if qi < sizejacind
          } // for covrow
        } // pi

        /** The indices of this sample leave the expanded format: only they were set. */
        for (unsigned int pi = 0; !banded && pi < sizejacind; ++pi)
        {
          jacindExpanded[nzji[pi]] = sizejacind;
        }

        /** J_j C J_j^T  = jacjCjacj.
         * But note that we actually compute J_j cov' J_j^T
         */
        vnl_fastops::ABt(jacjcovjacj, jacjcov, jacj);

        /** jacjCjacj = jacjCjacj+ jacjCjacj' - jacjdiagcovjacj */
        jacjdiagcov = jacj * diagcovsparse;
        vnl_fastops::ABt(jacjdiagcovjacj, jacjdiagcov, jacj);
        jacjcovjacj += jacjcovjacj.transpose();
        jacjcovjacj -= jacjdiagcovjacj;

        /** Compute 1st part of JCJ: Tr( J_j C J_j^T ). */
        for (unsigned int d = 0; d < outdim; ++d)
        {
          JCJ_j += jacjcovjacj[d][d];
        }

        /** Compute 2nd part of JCJ_j: 2 \sqrt{2} || J_j C J_j^T ||_F. */
        JCJ_j += 2.0 * sqrt2 * jacjcovjacj.frobenius_norm();

        /** Max_j [JCJ_j]. */
        maxJCJ = std::max(maxJCJ, JCJ_j);
      } // end loop over the samples of the chunk
      maxJJOfChunk[chunk] = maxJJ;
      maxJCJOfChunk[chunk] = maxJCJ;
    },
    nullptr);
  const double maxJJ = *std::max_element(maxJJOfChunk.begin(), maxJJOfChunk.end());
  const double maxJCJ = *std::max_element(maxJCJOfChunk.begin(), maxJCJOfChunk.end());

  /** Finalize progress information. */
  // progressObserver->PrintProgress( 1.0 );

  return Terms{ TrC, TrCC, maxJJ, maxJCJ };

} // end Compute()


/**
 * ************************* SampleFixedImageForJacobianTerms ************************
 */

template <typename TFixedImage, typename TTransform>
auto
ComputeJacobianTerms<TFixedImage, TTransform>::SampleFixedImageForJacobianTerms() const -> std::vector<ImageSampleType>
{
  /** Set up grid sampler. */
  const auto sampler = ImageGridSampler<TFixedImage>::New();
  sampler->SetInput(m_FixedImage);
  sampler->SetInputImageRegion(m_FixedImageRegion);
  sampler->SetMask(m_FixedImageMask);

  /** Determine grid spacing of sampler such that the desired
   * NumberOfJacobianMeasurements is achieved approximately.
   * Note that the actually obtained number of samples may be lower, due to masks.
   * This is taken into account at the end of this function.
   */
  sampler->SetNumberOfSamples(m_NumberOfJacobianMeasurements);

  /** Get samples and check the actually obtained number of samples. */
  sampler->Update();
  std::vector<ImageSampleType> & samples = Deref(sampler->GetOutput()).CastToSTLContainer();

  if (samples.empty())
  {
    itkExceptionMacro("No valid voxels (0/" << m_NumberOfJacobianMeasurements
                                            << ") found to estimate the AdaptiveStochasticGradientDescent parameters.");
  }
  return std::move(samples);

} // end SampleFixedImageForJacobianTerms()


} // end namespace itk

#endif // end #ifndef itkComputeJacobianTerms_hxx
