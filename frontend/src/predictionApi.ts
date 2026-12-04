
import type { SigningSequence } from './landmarkRecorder'

const API_BASE_URL = 'http://127.0.0.1:8000'

export interface PredictionResult {
  status: string
  predicted_sign: string | null
  target_sign: string
  target_match: boolean | null
  distance: number | null
  message: string
  experimental?: boolean
  preprocessing?: Record<string, unknown> | null
}

export async function predictSign(
  sequence: SigningSequence,
  signal?: AbortSignal
): Promise<PredictionResult> {
  const response = await fetch(
    `${API_BASE_URL}/api/predict`,
    {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(sequence),
      signal,
    }
  )

  if (!response.ok) {
    const details = await response.json().catch(
      () => null
    )

    console.error('CueIn API error:', details)

    throw new Error(
      `Prediction request failed (${response.status}).`
    )
  }

  const result: PredictionResult =
    await response.json()

  if (
    typeof result.status !== 'string' ||
    typeof result.message !== 'string'
  ) {
    throw new Error(
      'Invalid response from the prediction server.'
    )
  }

  return result
}
