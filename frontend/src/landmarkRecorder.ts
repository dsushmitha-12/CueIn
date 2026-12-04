
import type {
  HandLandmarkerResult,
  PoseLandmarkerResult,
} from '@mediapipe/tasks-vision'

export const RAW_FEATURE_COUNT = 158
export const MAX_RECORDING_MS = 10000
export const MAX_RECORDING_FRAMES = 600

const POSE_POINTS = [11, 12, 13, 14, 15, 16]

export interface SigningSequence {
  schema_version: '1.0'
  target_sign: string
  features: number[][]
  timestamps_ms: number[]
  width: number
  height: number
}

export interface RecordingSummary {
  targetSign: string
  frameCount: number
  featureCount: number
  durationSeconds: number
  handCoverage: number
  shoulderCoverage: number
  width: number
  height: number
  valid: boolean
  message: string
}

// Convert MediaPipe results into the same raw feature
// format used by our Python training pipeline.

export function extractRawFeatures(
  handResults: HandLandmarkerResult,
  poseResults: PoseLandmarkerResult
): number[] {
  const features = new Array<number>(
    RAW_FEATURE_COUNT
  ).fill(0)

  const bestScores = [-1, -1]

  // Left and right hand landmarks
  for (
    let handIndex = 0;
    handIndex < handResults.landmarks.length;
    handIndex++
  ) {
    const landmarks = handResults.landmarks[handIndex]

    const category =
      handResults.handedness[handIndex]?.[0]

    if (!category || landmarks.length !== 21) {
      continue
    }

    const side = category.categoryName.toLowerCase()

    const sideIndex =
      side === 'left' ? 0 :
      side === 'right' ? 1 : -1

    if (sideIndex === -1) continue

    const score = category.score

    if (
      !Number.isFinite(score) ||
      score <= bestScores[sideIndex]
    ) {
      continue
    }

    const coordinates = landmarks.flatMap(
      (point) => [point.x, point.y, point.z]
    )

    if (!coordinates.every(Number.isFinite)) {
      continue
    }

    const offset = sideIndex * 63

    coordinates.forEach((value, index) => {
      features[offset + index] = value
    })

    features[150 + sideIndex] = 1

    bestScores[sideIndex] = score
  }

  // Six upper-body landmarks
  const pose = poseResults.landmarks[0]

  if (pose) {
    POSE_POINTS.forEach((pointIndex, index) => {
      const point = pose[pointIndex]

      if (!point) return

      const visibility = Number.isFinite(
        point.visibility
      ) ? point.visibility : 0

      features[144 + index] = visibility

      const valid =
        visibility >= 0.6 &&
        Number.isFinite(point.x) &&
        Number.isFinite(point.y) &&
        Number.isFinite(point.z) &&
        point.x >= 0.02 &&
        point.x <= 0.98 &&
        point.y >= 0.02 &&
        point.y <= 0.98

      if (!valid) return

      const offset = 126 + index * 3

      features[offset] = point.x
      features[offset + 1] = point.y
      features[offset + 2] = point.z

      features[152 + index] = 1
    })
  }

  return features
}

export class LandmarkRecorder {
  private sequence: SigningSequence | null = null

  private firstTimestamp: number | null = null

  start(
    targetSign: string,
    width: number,
    height: number
  ) {
    this.firstTimestamp = null

    this.sequence = {
      schema_version: '1.0',
      target_sign: targetSign.toLowerCase(),
      features: [],
      timestamps_ms: [],
      width,
      height,
    }
  }

  isRecording(): boolean {
    return this.sequence !== null
  }

  getTarget(): string {
    return this.sequence?.target_sign ?? ''
  }

  addFrame(
    features: number[],
    timestamp: number,
    width: number,
    height: number
  ): boolean {
    const sequence = this.sequence

    if (!sequence) return false

    if (
      width !== sequence.width ||
      height !== sequence.height
    ) {
      throw new Error(
        'Camera dimensions changed during recording.'
      )
    }

    if (
      features.length !== RAW_FEATURE_COUNT ||
      !features.every(Number.isFinite) ||
      !Number.isFinite(timestamp)
    ) {
      throw new Error('Invalid landmark frame.')
    }

    if (this.firstTimestamp === null) {
      this.firstTimestamp = timestamp
    }

    const relativeTimestamp =
      timestamp - this.firstTimestamp

    const previousTimestamp =
      sequence.timestamps_ms.at(-1)

    if (
      previousTimestamp !== undefined &&
      relativeTimestamp <= previousTimestamp
    ) {
      return true
    }

    if (
      relativeTimestamp > MAX_RECORDING_MS ||
      sequence.features.length >= MAX_RECORDING_FRAMES
    ) {
      return false
    }

    sequence.features.push([...features])
    sequence.timestamps_ms.push(relativeTimestamp)

    return true
  }

  getFrameCount(): number {
    return this.sequence?.features.length ?? 0
  }

  getDuration(): number {
    const timestamps = this.sequence?.timestamps_ms

    if (!timestamps?.length) return 0

    return timestamps[timestamps.length - 1] / 1000
  }

  stop(): SigningSequence | null {
    const completed = this.sequence

    this.sequence = null
    this.firstTimestamp = null

    return completed
  }

  cancel() {
    this.sequence = null
    this.firstTimestamp = null
  }
}

export function summarizeRecording(
  sequence: SigningSequence
): RecordingSummary {
  const frameCount = sequence.features.length

  const handFrames = sequence.features.filter(
    (frame) => frame[150] === 1 || frame[151] === 1
  ).length

  const shoulderFrames = sequence.features.filter(
    (frame) => frame[152] === 1 && frame[153] === 1
  ).length

  const durationSeconds =
    (sequence.timestamps_ms.at(-1) ?? 0) / 1000

  let valid = true
  let message = 'Recording captured successfully.'

  if (frameCount < 5) {
    valid = false
    message = 'Recording is too short. Please try again.'
  } else if (handFrames === 0) {
    valid = false
    message = 'No hands were detected. Please try again.'
  } else if (shoulderFrames === 0) {
    valid = false
    message = 'Keep both shoulders visible and try again.'
  }

  return {
    targetSign: sequence.target_sign,
    frameCount,
    featureCount: RAW_FEATURE_COUNT,
    durationSeconds,
    handCoverage: frameCount
      ? (handFrames / frameCount) * 100
      : 0,
    shoulderCoverage: frameCount
      ? (shoulderFrames / frameCount) * 100
      : 0,
    width: sequence.width,
    height: sequence.height,
    valid,
    message,
  }
}
