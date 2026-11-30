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
#ifndef itkImpactImageToImageMetricJS_hxx
#define itkImpactImageToImageMetricJS_hxx

#include "itkImpactImageToImageMetricJS.h"
#include "itkImpactJS.h"
#include "itkStatisticsImageFilter.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <numeric>
#include <sstream>

namespace itk
{

template <typename TFixedImage, typename TMovingImage>
ImpactImageToImageMetric<TFixedImage, TMovingImage>::ImpactImageToImageMetric()
{
  this->SetUseImageSampler(true);
  this->SetUseFixedImageLimiter(false);
  this->SetUseMovingImageLimiter(false);
}

template <typename TFixedImage, typename TMovingImage>
ImpactImageToImageMetric<TFixedImage, TMovingImage>::~ImpactImageToImageMetric()
{
  this->ReleaseLevel();
}

template <typename TFixedImage, typename TMovingImage>
void
ImpactImageToImageMetric<TFixedImage, TMovingImage>::ReleaseLevel()
{
  if (m_Level >= 0)
  {
    impact_js_free(m_Level);
    m_Level = -1;
  }
}

/** A JSON string. */
inline std::string
ImpactJSONString(const std::string & text)
{
  std::string quoted = "\"";
  for (const char c : text)
  {
    if (c == '"' || c == '\\')
    {
      quoted += '\\';
    }
    quoted += c;
  }
  return quoted + "\"";
}

template <typename TFixedImage, typename TMovingImage>
std::string
ImpactImageToImageMetric<TFixedImage, TMovingImage>::LevelConfiguration() const
{
  std::ostringstream json;
  json << "{\"mode\":" << ImpactJSONString(m_Mode) << ",\"seed\":" << m_Seed
       << ",\"mixed_precision\":" << (m_UseMixedPrecision ? "true" : "false") << ",\"models\":[";
  std::size_t layer = 0;
  for (std::size_t i = 0; i < m_FixedModelsConfiguration.size(); ++i)
  {
    const ImpactModelConfiguration & model = m_FixedModelsConfiguration[i];
    std::string                      mask;
    for (const bool kept : model.GetLayersMask())
    {
      mask += kept ? '1' : '0';
    }
    json << (i ? "," : "") << "{\"ref\":" << ImpactJSONString(model.GetModelPath())
         << ",\"layers_mask\":" << ImpactJSONString(mask)
         << ",\"feature_normalization\":" << ImpactJSONString(model.GetFeatureNormalization()) << ",\"pca\":[";
    for (unsigned int k = 0; k < NumberOfKeptLayers(model); ++k, ++layer)
    {
      json << (k ? "," : "") << (layer < m_PCA.size() ? m_PCA[layer] : 0u);
    }
    json << "]}";
  }
  json << "],\"distances\":[";
  for (std::size_t l = 0; l < m_Distance.size(); ++l)
  {
    json << (l ? "," : "") << ImpactJSONString(m_Distance[l]);
  }
  json << "]}";
  return json.str();
}

template <typename TFixedImage, typename TMovingImage>
void
ImpactImageToImageMetric<TFixedImage, TMovingImage>::ImageMetadata(const FixedImageType * image,
                                                                   float                  stats[4],
                                                                   double                 direction[9])
{
  const auto statistics = StatisticsImageFilter<FixedImageType>::New();
  statistics->SetInput(image);
  statistics->Update();
  stats[0] = static_cast<float>(statistics->GetMinimum());
  stats[1] = static_cast<float>(statistics->GetMaximum());
  stats[2] = static_cast<float>(statistics->GetMean());
  stats[3] = static_cast<float>(statistics->GetSigma());
  std::fill(direction, direction + 9, 0.0);
  for (unsigned int r = 0; r < FixedImageDimension; ++r)
  {
    for (unsigned int c = 0; c < FixedImageDimension; ++c)
    {
      direction[r * 3 + c] = static_cast<double>(std::llround(image->GetDirection()(r, c)));
    }
  }
}

template <typename TFixedImage, typename TMovingImage>
void
ImpactImageToImageMetric<TFixedImage, TMovingImage>::ExtractFeaturesMaps(int side)
{
  using ImageType = FixedImageType; // fixed and moving images are of one type in elastix
  const ImageType *        image = side ? ImpactMovingImage() : ImpactFixedImage();
  const InterpolatorType * interpolator =
    side ? Superclass::m_Interpolator.GetPointer() : m_FixedInterpolator.GetPointer();
  const auto &           configs = side ? m_MovingModelsConfiguration : m_FixedModelsConfiguration;
  constexpr unsigned int dimension = FixedImageDimension;
  const auto &           oldSize = image->GetLargestPossibleRegion().GetSize();
  const auto &           oldSpacing = image->GetSpacing();

  float  stats[4];
  double direction[9];
  ImageMetadata(image, stats, direction);

  std::size_t layer = 0;
  for (std::size_t model = 0; model < configs.size(); ++model)
  {
    // The image on the model's grid, as ImageToTensorFilter samples it: the image's origin and axes, a size rounded
    // from its extent over the voxel size, and the step that size takes to span the extent.
    typename ImageType::SizeType    newSize;
    typename ImageType::SpacingType newSpacing;
    SizeValueType                   numberOfPixels = 1;
    for (unsigned int d = 0; d < dimension; ++d)
    {
      newSize[d] = static_cast<SizeValueType>(oldSize[d] * oldSpacing[d] / configs[model].GetVoxelSize()[d] + 0.5);
      newSpacing[d] = oldSize[d] * oldSpacing[d] / newSize[d];
      numberOfPixels *= newSize[d];
    }
    std::vector<float> buffer(numberOfPixels, 0.0f);
    for (SizeValueType linear = 0; linear < numberOfPixels; ++linear)
    {
      ContinuousIndex<typename ImageType::PointType::ValueType, dimension> index;
      SizeValueType                                                        remainder = linear;
      for (unsigned int d = 0; d < dimension; ++d)
      {
        index[d] = (remainder % newSize[d]) * newSpacing[d] / oldSpacing[d];
        remainder /= newSize[d];
      }
      typename ImageType::PointType point;
      image->TransformContinuousIndexToPhysicalPoint(index, point);
      if (interpolator->IsInsideBuffer(point))
      {
        buffer[linear] = static_cast<float>(interpolator->Evaluate(point));
      }
    }

    const unsigned int        kept = NumberOfKeptLayers(configs[model]);
    std::vector<unsigned int> shapes(4 * kept);
    const int                 extracted = impact_js_extract(m_Level,
                                            side,
                                            static_cast<int>(model),
                                            buffer.data(),
                                            static_cast<int>(newSize[0]),
                                            static_cast<int>(newSize[1]),
                                            static_cast<int>(newSize[2]),
                                            stats,
                                            direction,
                                            shapes.data(),
                                            static_cast<int>(kept));
    if (extracted != static_cast<int>(kept))
    {
      itkExceptionMacro("IMPACT: model " << model << " gave " << extracted << " layers, its LayersMask keeps " << kept);
    }

    for (unsigned int k = 0; k < kept; ++k, ++layer)
    {
      // The map's grid (AllocateFeatureImage): the image's origin and direction, the image's extent over its size.
      const auto                        geometry = MapGeometry::New();
      typename MapGeometry::SizeType    size;
      typename MapGeometry::SpacingType spacing;
      for (unsigned int d = 0; d < dimension; ++d)
      {
        size[d] = shapes[4 * k + 1 + d];
        spacing[d] = oldSize[d] * oldSpacing[d] / size[d];
      }
      geometry->SetRegions(typename MapGeometry::RegionType(size));
      geometry->SetSpacing(spacing);
      geometry->SetOrigin(image->GetOrigin());
      geometry->SetDirection(image->GetDirection());
      if (side == 0)
      {
        m_Layers.push_back({ shapes[4 * k], geometry, nullptr });
      }
      else if (layer >= m_Layers.size() || m_Layers[layer].channels != shapes[4 * k])
      {
        itkExceptionMacro("IMPACT: the moving image's layer " << layer << " has " << shapes[4 * k]
                                                              << " channels, not the fixed image's");
      }
      else
      {
        m_Layers[layer].moving = geometry;
      }
    }
  }
  if (side == 1 && layer != m_Layers.size())
  {
    itkExceptionMacro("IMPACT: " << m_Layers.size() << " fixed and " << layer << " moving feature maps");
  }
}

template <typename TFixedImage, typename TMovingImage>
void
ImpactImageToImageMetric<TFixedImage, TMovingImage>::Initialize()
{
  Superclass::Initialize();
  m_LossNormalization.Reset(); // each resolution starts at 1 again
  m_FixedInterpolator->SetInputImage(this->ImpactFixedImage());
  if (m_ImpactMovingImage)
  {
    Superclass::m_Interpolator->SetInputImage(m_ImpactMovingImage);
  }
  m_RandomGenerator = std::mt19937(m_Seed > 0 ? m_Seed : static_cast<unsigned int>(time(nullptr)));

  if (m_Mode != "Static" && m_Mode != "Jacobian")
  {
    itkExceptionMacro("IMPACT has no mode " << m_Mode << ": Static or Jacobian.");
  }
  if (!(m_FixedModelsConfiguration == m_MovingModelsConfiguration))
  {
    itkExceptionMacro("IMPACT in this build takes one model list for both images (ImpactModelsPath), not "
                      "ImpactFixedModelsPath and ImpactMovingModelsPath.");
  }

  this->ReleaseLevel();
  m_Level = impact_js_create(this->LevelConfiguration().c_str());
  m_Layers.clear();
  if (m_Mode == "Static")
  {
    this->ExtractFeaturesMaps(0);
    this->ExtractFeaturesMaps(1);
  }
  else
  {
    this->JacobianLayers();
  }

  if (m_SubsetFeatures.size() != m_Layers.size() || m_LayersWeight.size() != m_Layers.size())
  {
    itkExceptionMacro("IMPACT: " << m_Layers.size() << " kept layers, " << m_SubsetFeatures.size()
                                 << " SubsetFeatures and " << m_LayersWeight.size() << " LayersWeight");
  }
  m_FeaturesIndexes.clear();
  for (std::size_t l = 0; l < m_Layers.size(); ++l)
  {
    m_SubsetFeatures[l] = std::clamp<unsigned int>(m_SubsetFeatures[l], 1, m_Layers[l].channels);
    m_FeaturesIndexes.emplace_back(m_Layers[l].channels);
    std::iota(m_FeaturesIndexes[l].begin(), m_FeaturesIndexes[l].end(), 0);
  }

  if (m_NormalizeLosses)
  {
    // Latched at the transform this resolution starts from, as the native metric does.
    this->GetValue(this->m_Transform->GetParameters());
  }
}

template <typename TFixedImage, typename TMovingImage>
void
ImpactImageToImageMetric<TFixedImage, TMovingImage>::UpdateMovingFeaturesMaps()
{
  if (m_Mode == "Static")
  {
    this->ExtractFeaturesMaps(1);
  }
}

template <typename TFixedImage, typename TMovingImage>
void
ImpactImageToImageMetric<TFixedImage, TMovingImage>::JacobianLayers()
{
  ImageMetadata(ImpactFixedImage(), m_Statistics, m_Directions);
  ImageMetadata(ImpactMovingImage(), m_Statistics + 4, m_Directions + 9);
  for (std::size_t model = 0; model < m_FixedModelsConfiguration.size(); ++model)
  {
    const ImpactModelConfiguration & config = m_FixedModelsConfiguration[model];
    if (config.GetPatchSize().size() != FixedImageDimension)
    {
      itkExceptionMacro("IMPACT: model " << model << " takes " << config.GetPatchSize().size() << "-D patches, the image is "
                                         << FixedImageDimension << "-D.");
    }
    const unsigned int        kept = NumberOfKeptLayers(config);
    std::vector<unsigned int> channels(kept);
    const int got = impact_js_channels(m_Level, static_cast<int>(model), channels.data(), static_cast<int>(kept));
    if (got != static_cast<int>(kept))
    {
      itkExceptionMacro("IMPACT: model " << model << " gave " << got << " layers, its LayersMask keeps " << kept);
    }
    for (const unsigned int c : channels)
    {
      m_Layers.push_back({ c, nullptr, nullptr });
    }
  }
}

template <typename TFixedImage, typename TMovingImage>
auto
ImpactImageToImageMetric<TFixedImage, TMovingImage>::PatchPoint(const FixedImagePointType & center,
                                                                const std::vector<float> &  offset) const
  -> FixedImagePointType
{
  const auto &        direction = this->GetFixedImage()->GetDirection();
  FixedImagePointType point(center);
  const unsigned int  n = std::min<unsigned int>(FixedImageDimension, static_cast<unsigned int>(offset.size()));
  for (unsigned int j = 0; j < n; ++j)
  {
    if (offset[j] == 0.0f)
    {
      continue;
    }
    for (unsigned int r = 0; r < FixedImageDimension; ++r)
    {
      point[r] += direction[r][j] * offset[j];
    }
  }
  return point;
}

template <typename TFixedImage, typename TMovingImage>
bool
ImpactImageToImageMetric<TFixedImage, TMovingImage>::SampleCheck(const FixedImagePointType & fixedPoint) const
{
  const MovingImagePointType mappedPoint = this->TransformPoint(fixedPoint);
  if (!Superclass::m_Interpolator->IsInsideBuffer(mappedPoint))
  {
    return false;
  }
  const auto * const mask = this->GetMovingImageMask();
  return mask == nullptr || mask->IsInsideInWorldSpace(mappedPoint);
}

template <typename TFixedImage, typename TMovingImage>
std::vector<unsigned int>
ImpactImageToImageMetric<TFixedImage, TMovingImage>::GetSubsetOfFeatures(
  const std::vector<unsigned int> & featuresIndex,
  int                               n) const
{
  if (featuresIndex.size() == static_cast<size_t>(n))
  {
    return featuresIndex;
  }
  std::vector<unsigned int> shuffled = featuresIndex;
  std::shuffle(shuffled.begin(), shuffled.end(), m_RandomGenerator);
  shuffled.resize(n);
  return shuffled;
}

template <typename TFixedImage, typename TMovingImage>
void
ImpactImageToImageMetric<TFixedImage, TMovingImage>::Evaluate(const ParametersType & parameters,
                                                              MeasureType &          value,
                                                              DerivativeType *       derivative) const
{
  this->BeforeThreadedGetValueAndDerivative(parameters);

  const ImageSampleContainerType & samples = *this->GetImageSampler()->GetOutput();
  std::vector<FixedImagePointType> points;
  if (m_Mode == "Jacobian")
  {
    for (std::size_t s = 0; s < samples.size(); ++s)
    {
      points.push_back(samples[s].m_ImageCoordinates);
    }
    this->EvaluateJacobian(points, value, derivative);
    return;
  }
  for (std::size_t s = 0; s < samples.size(); ++s)
  {
    if (this->SampleCheck(samples[s].m_ImageCoordinates))
    {
      points.push_back(samples[s].m_ImageCoordinates);
    }
  }
  Superclass::m_NumberOfPixelsCounted = points.size();
  this->CheckNumberOfSamples();

  const std::size_t  layers = m_Layers.size(), n = points.size();
  std::vector<float> fixed(layers * n * 3), moving(layers * n * 3);
  for (std::size_t i = 0; i < n; ++i)
  {
    const MovingImagePointType mapped = this->TransformPoint(points[i]);
    for (std::size_t l = 0; l < layers; ++l)
    {
      const auto f = m_Layers[l].fixed->template TransformPhysicalPointToContinuousIndex<double>(points[i]);
      const auto m = m_Layers[l].moving->template TransformPhysicalPointToContinuousIndex<double>(mapped);
      for (unsigned int d = 0; d < 3; ++d)
      {
        fixed[(l * n + i) * 3 + d] = static_cast<float>(f[d]);
        moving[(l * n + i) * 3 + d] = static_cast<float>(m[d]);
      }
    }
  }

  // The channels each layer compares at this evaluation, drawn as the native metric draws them.
  std::vector<unsigned int> channels, counts;
  bool                      every = true;
  for (std::size_t l = 0; l < layers; ++l)
  {
    const std::vector<unsigned int> subset = this->GetSubsetOfFeatures(m_FeaturesIndexes[l], m_SubsetFeatures[l]);
    channels.insert(channels.end(), subset.begin(), subset.end());
    counts.push_back(subset.size());
    every = every && subset.size() == m_Layers[l].channels;
  }

  std::vector<double> sums(layers);
  std::vector<float>  gradients(derivative ? layers * n * 3 : 0);
  impact_js_evaluate(m_Level,
                     static_cast<int>(n),
                     static_cast<int>(layers),
                     fixed.data(),
                     moving.data(),
                     every ? nullptr : channels.data(),
                     every ? nullptr : counts.data(),
                     derivative != nullptr,
                     sums.data(),
                     gradients.data());

  std::vector<double> scale;
  value = this->CombineLayers(sums, n, scale);
  if (derivative == nullptr)
  {
    return;
  }

  // d(loss)/d(moving index) to physical space as BSplineInterpolateImageFunction::EvaluateDerivative turns it
  // (divided by the spacing, then through the direction), and through the transform's Jacobian.
  derivative->SetSize(this->GetNumberOfParameters());
  derivative->Fill(DerivativeValueType{});
  TransformJacobianType      jacobian;
  NonZeroJacobianIndicesType nonZero(this->m_AdvancedTransform->GetNumberOfNonZeroJacobianIndices());
  for (std::size_t i = 0; i < n; ++i)
  {
    double gradient[3] = { 0, 0, 0 };
    for (std::size_t l = 0; l < layers; ++l)
    {
      const auto & spacing = m_Layers[l].moving->GetSpacing();
      const auto & direction = m_Layers[l].moving->GetDirection();
      for (unsigned int r = 0; r < 3; ++r)
      {
        for (unsigned int c = 0; c < 3; ++c)
        {
          gradient[r] += scale[l] * direction(r, c) * gradients[(l * n + i) * 3 + c] / spacing[c];
        }
      }
    }
    this->m_AdvancedTransform->GetJacobian(points[i], jacobian, nonZero);
    for (std::size_t k = 0; k < nonZero.size(); ++k)
    {
      (*derivative)[nonZero[k]] +=
        gradient[0] * jacobian(0, k) + gradient[1] * jacobian(1, k) + gradient[2] * jacobian(2, k);
    }
  }
}

template <typename TFixedImage, typename TMovingImage>
auto
ImpactImageToImageMetric<TFixedImage, TMovingImage>::CombineLayers(const std::vector<double> & sums,
                                                                   std::size_t                 n,
                                                                   std::vector<double> &       scale) const
  -> MeasureType
{
  // Each layer's mean over the points, weighed, and divided by its value at the level's start (LossPerThreadStruct).
  MeasureType value{};
  scale.assign(sums.size(), 0.0);
  for (std::size_t l = 0; l < sums.size(); ++l)
  {
    const double layerValue = sums[l] / static_cast<double>(n);
    const double factor = m_NormalizeLosses ? m_LossNormalization.Latch(l, layerValue) : 1.0;
    value += m_LayersWeight[l] * factor * layerValue;
    scale[l] = m_LayersWeight[l] * factor / static_cast<double>(n);
  }
  return value;
}

template <typename TFixedImage, typename TMovingImage>
void
ImpactImageToImageMetric<TFixedImage, TMovingImage>::EvaluateJacobian(const std::vector<FixedImagePointType> & samples,
                                                                      MeasureType &                            value,
                                                                      DerivativeType * derivative) const
{
  const auto &       configs = m_FixedModelsConfiguration;
  const auto * const mask = this->GetMovingImageMask();

  // The points whose every model's patch maps inside the moving image and its mask (GeneratePatchIndex).
  std::vector<FixedImagePointType> points;
  for (const FixedImagePointType & center : samples)
  {
    bool inside = true;
    for (std::size_t model = 0; inside && model < configs.size(); ++model)
    {
      for (const std::vector<float> & offset : configs[model].GetPatchIndex())
      {
        const MovingImagePointType mapped = this->TransformPoint(this->PatchPoint(center, offset));
        if (!Superclass::m_Interpolator->IsInsideBuffer(mapped) ||
            (mask != nullptr && !mask->IsInsideInWorldSpace(mapped)))
        {
          inside = false;
          break;
        }
      }
    }
    if (inside)
    {
      points.push_back(center);
    }
  }
  Superclass::m_NumberOfPixelsCounted = points.size();
  this->CheckNumberOfSamples();
  const std::size_t n = points.size(), layers = m_Layers.size();
  value = MeasureType{};
  if (derivative != nullptr)
  {
    derivative->SetSize(this->GetNumberOfParameters());
    derivative->Fill(DerivativeValueType{});
  }
  if (n == 0)
  {
    return;
  }

  // The channels each layer compares at this evaluation, drawn as the native metric draws them.
  std::vector<std::vector<unsigned int>> subsets(layers);
  for (std::size_t l = 0; l < layers; ++l)
  {
    subsets[l] = this->GetSubsetOfFeatures(m_FeaturesIndexes[l], m_SubsetFeatures[l]);
  }

  // A batch of points at a time where every layer's loss is a sum over the points (2^19 patch pixels, as a browser's
  // device holds them); NCC and Dice compare the points together, in one call.
  const bool separable = std::all_of(m_Distance.begin(), m_Distance.end(), [](const std::string & distance) {
    return distance == "L1" || distance == "L2" || distance == "Cosine" || distance == "L1Cosine";
  });
  constexpr std::size_t batchPixels = std::size_t{ 1 } << 19;

  // Each layer's sum of the points' losses, and per layer and point the derivative of that sum with respect to the
  // point: the derivative to each pixel of its moving patch along the moving image's gradient there, summed.
  std::vector<double> sums(layers, 0.0), pointGradients(derivative != nullptr ? layers * n * 3 : 0, 0.0);
  std::vector<float>  fixedValues, movingValues, movingGradients, gradients;
  std::size_t         layer = 0;
  bool                first = true;
  for (std::size_t model = 0; model < configs.size(); ++model)
  {
    const std::vector<std::vector<float>> & offsets = configs[model].GetPatchIndex();
    const std::vector<int64_t> &            size = configs[model].GetPatchSize(); // x, y, z
    const std::size_t                       v = offsets.size();
    if (v != static_cast<std::size_t>(size[0] * size[1] * size[2]))
    {
      itkExceptionMacro("IMPACT: model " << model << "'s patch holds " << v << " offsets, not its PatchSize's pixels");
    }
    const unsigned int        kept = NumberOfKeptLayers(configs[model]);
    std::vector<unsigned int> channels, counts;
    bool                      every = true;
    for (unsigned int k = 0; k < kept; ++k)
    {
      const std::vector<unsigned int> & subset = subsets[layer + k];
      channels.insert(channels.end(), subset.begin(), subset.end());
      counts.push_back(subset.size());
      every = every && subset.size() == m_Layers[layer + k].channels;
    }
    const std::size_t   batch = separable ? std::clamp<std::size_t>(batchPixels / v, 1, n) : n;
    std::vector<double> values(kept);
    for (std::size_t begin = 0; begin < n; begin += batch)
    {
      const std::size_t b = std::min(batch, n - begin);
      fixedValues.assign(b * v, 0.0f);
      movingValues.assign(b * v, 0.0f);
      movingGradients.assign(derivative != nullptr ? b * v * 3 : 0, 0.0f);
      for (std::size_t s = 0; s < b; ++s)
      {
        for (std::size_t i = 0; i < v; ++i)
        {
          // The fixed image by its cubic B-spline, the moving image by the metric's interpolator through the
          // transform, with its gradient (EvaluateFixedImagesPatchValue, EvaluateMovingImagesPatchValuesAndJacobians).
          const FixedImagePointType point = this->PatchPoint(points[begin + s], offsets[i]);
          fixedValues[s * v + i] = static_cast<float>(m_FixedInterpolator->Evaluate(point));
          RealType                  movingValue{};
          MovingImageDerivativeType movingGradient;
          this->EvaluateMovingImageValueAndDerivative(
            this->TransformPoint(point), movingValue, derivative != nullptr ? &movingGradient : nullptr);
          movingValues[s * v + i] = static_cast<float>(movingValue);
          if (derivative != nullptr)
          {
            for (unsigned int d = 0; d < 3; ++d)
            {
              movingGradients[(s * v + i) * 3 + d] = static_cast<float>(movingGradient[d]);
            }
          }
        }
      }
      gradients.assign(derivative != nullptr ? kept * b * v : 0, 0.0f);
      impact_js_evaluate_patches(m_Level,
                                 static_cast<int>(model),
                                 static_cast<int>(b),
                                 static_cast<int>(size[2]),
                                 static_cast<int>(size[1]),
                                 static_cast<int>(size[0]),
                                 fixedValues.data(),
                                 movingValues.data(),
                                 m_Statistics,
                                 m_Directions,
                                 every ? nullptr : channels.data(),
                                 every ? nullptr : counts.data(),
                                 static_cast<int>(kept),
                                 first,
                                 derivative != nullptr,
                                 values.data(),
                                 gradients.data());
      first = false;
      for (unsigned int k = 0; k < kept; ++k)
      {
        sums[layer + k] += values[k];
        if (derivative == nullptr)
        {
          continue;
        }
        for (std::size_t s = 0; s < b; ++s)
        {
          double * const at = &pointGradients[((layer + k) * n + begin + s) * 3];
          for (std::size_t i = 0; i < v; ++i)
          {
            const double g = gradients[(k * b + s) * v + i];
            for (unsigned int d = 0; d < 3; ++d)
            {
              at[d] += g * movingGradients[(s * v + i) * 3 + d];
            }
          }
        }
      }
    }
    layer += kept;
  }

  std::vector<double> scale;
  value = this->CombineLayers(sums, n, scale);
  if (derivative == nullptr)
  {
    return;
  }

  // Through the transform's Jacobian at the point (ComputeValueAndDerivativeJacobian's bmm).
  TransformJacobianType      jacobian;
  NonZeroJacobianIndicesType nonZero(this->m_AdvancedTransform->GetNumberOfNonZeroJacobianIndices());
  for (std::size_t i = 0; i < n; ++i)
  {
    double gradient[3] = { 0, 0, 0 };
    for (std::size_t l = 0; l < layers; ++l)
    {
      for (unsigned int d = 0; d < 3; ++d)
      {
        gradient[d] += scale[l] * pointGradients[(l * n + i) * 3 + d];
      }
    }
    this->m_AdvancedTransform->GetJacobian(points[i], jacobian, nonZero);
    for (std::size_t k = 0; k < nonZero.size(); ++k)
    {
      (*derivative)[nonZero[k]] +=
        gradient[0] * jacobian(0, k) + gradient[1] * jacobian(1, k) + gradient[2] * jacobian(2, k);
    }
  }
}

template <typename TFixedImage, typename TMovingImage>
auto
ImpactImageToImageMetric<TFixedImage, TMovingImage>::GetValue(const ParametersType & parameters) const -> MeasureType
{
  MeasureType value{};
  this->Evaluate(parameters, value, nullptr);
  return value;
}

template <typename TFixedImage, typename TMovingImage>
void
ImpactImageToImageMetric<TFixedImage, TMovingImage>::GetDerivative(const ParametersType & parameters,
                                                                   DerivativeType &       derivative) const
{
  MeasureType value{};
  this->Evaluate(parameters, value, &derivative);
}

template <typename TFixedImage, typename TMovingImage>
void
ImpactImageToImageMetric<TFixedImage, TMovingImage>::GetValueAndDerivative(const ParametersType & parameters,
                                                                           MeasureType &          value,
                                                                           DerivativeType &       derivative) const
{
  this->Evaluate(parameters, value, &derivative);
}

} // end namespace itk

#endif // end #ifndef itkImpactImageToImageMetricJS_hxx
