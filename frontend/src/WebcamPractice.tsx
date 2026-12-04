
import { useEffect, useRef, useState } from 'react'

import {
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
  DrawingUtils,
} from '@mediapipe/tasks-vision'

import {
  LandmarkRecorder,
  extractRawFeatures,
  summarizeRecording,
  MAX_RECORDING_MS,
} from './landmarkRecorder'

import type {
  RecordingSummary,
} from './landmarkRecorder'

import { predictSign } from './predictionApi'

import type {
  PredictionResult,
} from './predictionApi'

const UPPER_BODY_POINTS = [11, 12, 13, 14, 15, 16]

const UPPER_BODY_CONNECTIONS = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
]

interface WebcamPracticeProps {
  selectedSign: string
  onBusyChange: (busy: boolean) => void
}

function WebcamPractice({
  selectedSign,
  onBusyChange,
}: WebcamPracticeProps) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)

  const streamRef = useRef<MediaStream | null>(null)

  const landmarkerRef =
    useRef<HandLandmarker | null>(null)

  const poseLandmarkerRef =
    useRef<PoseLandmarker | null>(null)

  const animationRef = useRef<number | null>(null)
  const recordingTimerRef = useRef<number | null>(null)

  const lastVideoTimeRef = useRef(-1)

  const recorderRef =
    useRef<LandmarkRecorder | null>(null)

  const requestRef =
    useRef<AbortController | null>(null)

  const [cameraOn, setCameraOn] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const [handCount, setHandCount] = useState(0)
  const [poseDetected, setPoseDetected] = useState(false)
  const [elbowCount, setElbowCount] = useState(0)

  const [recording, setRecording] = useState(false)
  const [recordingTarget, setRecordingTarget] = useState('')
  const [frameCount, setFrameCount] = useState(0)
  const [duration, setDuration] = useState(0)

  const [summary, setSummary] =
    useState<RecordingSummary | null>(null)

  const [analyzing, setAnalyzing] = useState(false)

  const [prediction, setPrediction] =
    useState<PredictionResult | null>(null)

  const clearRecordingTimer = () => {
    if (recordingTimerRef.current !== null) {
      window.clearTimeout(recordingTimerRef.current)
      recordingTimerRef.current = null
    }
  }

  // Finish recording and send landmarks to FastAPI
  const finishRecording = async () => {
    clearRecordingTimer()

    const sequence = recorderRef.current?.stop()

    if (!sequence) return

    setRecording(false)

    const result = summarizeRecording(sequence)

    setSummary(result)
    setFrameCount(result.frameCount)
    setDuration(result.durationSeconds)

    console.log('CueIn recording summary:', result)

    if (!result.valid) {
      onBusyChange(false)
      return
    }

    setAnalyzing(true)
    setPrediction(null)
    setError('')

    const controller = new AbortController()

    requestRef.current = controller

    const timeout = window.setTimeout(
      () => controller.abort(),
      30000
    )

    try {
      const response = await predictSign(
        sequence,
        controller.signal
      )

      if (requestRef.current !== controller) return

      setPrediction(response)

      console.log(
        'CueIn recognition result:',
        response
      )
    } catch (err) {
      if (requestRef.current !== controller) return

      console.error('Prediction error:', err)

      setError(
        'Could not analyze your sign. Make sure the ' +
        'FastAPI backend is running on port 8000 ' +
        'and try recording again.'
      )
    } finally {
      window.clearTimeout(timeout)

      if (requestRef.current === controller) {
        requestRef.current = null

        setAnalyzing(false)
        onBusyChange(false)
      }
    }
  }

  const cancelRecording = () => {
    clearRecordingTimer()

    recorderRef.current?.cancel()

    requestRef.current?.abort()
    requestRef.current = null

    setRecording(false)
    setAnalyzing(false)
    setFrameCount(0)
    setDuration(0)
    setSummary(null)
    setPrediction(null)
    setError('')

    onBusyChange(false)
  }

  const stopCamera = () => {
    cancelRecording()

    if (animationRef.current !== null) {
      cancelAnimationFrame(animationRef.current)
      animationRef.current = null
    }

    streamRef.current?.getTracks().forEach(
      (track) => track.stop()
    )

    streamRef.current = null

    if (videoRef.current) {
      videoRef.current.srcObject = null
    }

    const canvas = canvasRef.current

    if (canvas) {
      canvas.getContext('2d')?.clearRect(
        0, 0, canvas.width, canvas.height
      )
    }

    lastVideoTimeRef.current = -1

    setCameraOn(false)
    setHandCount(0)
    setPoseDetected(false)
    setElbowCount(0)
  }

  const startRecording = () => {
    const video = videoRef.current

    if (
      !video ||
      !cameraOn ||
      analyzing ||
      requestRef.current ||
      recorderRef.current?.isRecording()
    ) {
      return
    }

    if (!poseDetected) {
      setError(
        'Please make sure both shoulders are visible.'
      )
      return
    }

    if (
      video.videoWidth <= 0 ||
      video.videoHeight <= 0
    ) {
      setError('Camera is not ready yet.')
      return
    }

    setError('')
    setSummary(null)
    setPrediction(null)

    const recorder = new LandmarkRecorder()

    recorder.start(
      selectedSign,
      video.videoWidth,
      video.videoHeight
    )

    recorderRef.current = recorder

    setRecordingTarget(selectedSign)
    setFrameCount(0)
    setDuration(0)
    setRecording(true)

    onBusyChange(true)

    recordingTimerRef.current = window.setTimeout(
      () => void finishRecording(),
      MAX_RECORDING_MS
    )
  }

  const detectLandmarks = (timestamp: number) => {
    const video = videoRef.current
    const canvas = canvasRef.current

    const handLandmarker = landmarkerRef.current
    const poseLandmarker = poseLandmarkerRef.current

    if (
      !video ||
      !canvas ||
      !handLandmarker ||
      !poseLandmarker ||
      !streamRef.current
    ) {
      return
    }

    try {
      if (
        video.readyState >= 2 &&
        video.videoWidth > 0 &&
        video.videoHeight > 0 &&
        video.currentTime !== lastVideoTimeRef.current
      ) {
        lastVideoTimeRef.current = video.currentTime

        if (
          canvas.width !== video.videoWidth ||
          canvas.height !== video.videoHeight
        ) {
          canvas.width = video.videoWidth
          canvas.height = video.videoHeight
        }

        const ctx = canvas.getContext('2d')

        if (ctx) {
          ctx.clearRect(
            0, 0, canvas.width, canvas.height
          )

          const handResults =
            handLandmarker.detectForVideo(
              video,
              timestamp
            )

          const poseResults =
            poseLandmarker.detectForVideo(
              video,
              timestamp
            )

          const drawingUtils = new DrawingUtils(ctx)

          let upperBodyVisible = false
          let visibleElbows = 0

          for (const landmarks of poseResults.landmarks) {
            const visible = (index: number) => {
              const point = landmarks[index]

              if (!point) return false

              return (
                (point.visibility ?? 0) >= 0.6 &&
                point.x >= 0.02 &&
                point.x <= 0.98 &&
                point.y >= 0.02 &&
                point.y <= 0.98
              )
            }

            upperBodyVisible =
              visible(11) && visible(12)

            visibleElbows =
              Number(visible(13)) +
              Number(visible(14))

            ctx.strokeStyle = '#38BDF8'
            ctx.lineWidth = 4

            for (
              const [start, end]
              of UPPER_BODY_CONNECTIONS
            ) {
              if (!visible(start) || !visible(end)) {
                continue
              }

              const pointA = landmarks[start]
              const pointB = landmarks[end]

              ctx.beginPath()

              ctx.moveTo(
                pointA.x * canvas.width,
                pointA.y * canvas.height
              )

              ctx.lineTo(
                pointB.x * canvas.width,
                pointB.y * canvas.height
              )

              ctx.stroke()
            }

            ctx.fillStyle = '#FACC15'

            for (const index of UPPER_BODY_POINTS) {
              if (!visible(index)) continue

              const point = landmarks[index]

              ctx.beginPath()

              ctx.arc(
                point.x * canvas.width,
                point.y * canvas.height,
                6,
                0,
                2 * Math.PI
              )

              ctx.fill()
            }
          }

          for (const landmarks of handResults.landmarks) {
            drawingUtils.drawConnectors(
              landmarks,
              HandLandmarker.HAND_CONNECTIONS,
              {
                color: '#00FF88',
                lineWidth: 3,
              }
            )

            drawingUtils.drawLandmarks(
              landmarks,
              {
                color: '#FF4444',
                radius: 4,
              }
            )
          }

          setHandCount(handResults.landmarks.length)
          setPoseDetected(upperBodyVisible)
          setElbowCount(visibleElbows)

          const recorder = recorderRef.current

          if (recorder?.isRecording()) {
            const features = extractRawFeatures(
              handResults,
              poseResults
            )

            const continueRecording = recorder.addFrame(
              features,
              video.currentTime * 1000,
              video.videoWidth,
              video.videoHeight
            )

            setFrameCount(recorder.getFrameCount())
            setDuration(recorder.getDuration())

            if (!continueRecording) {
              void finishRecording()
            }
          }
        }
      }

      animationRef.current =
        requestAnimationFrame(detectLandmarks)
    } catch (err) {
      console.error('Landmark detection error:', err)

      stopCamera()

      setError(
        'Landmark detection stopped. ' +
        'Please restart the camera.'
      )
    }
  }

  const startCamera = async () => {
    if (loading || streamRef.current) return

    setLoading(true)
    setError('')

    try {
      const vision =
        await FilesetResolver.forVisionTasks(
          'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.0/wasm'
        )

      if (!landmarkerRef.current) {
        landmarkerRef.current =
          await HandLandmarker.createFromOptions(
            vision,
            {
              baseOptions: {
                modelAssetPath:
                  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
                delegate: 'CPU',
              },
              runningMode: 'VIDEO',
              numHands: 2,
              minHandDetectionConfidence: 0.5,
              minHandPresenceConfidence: 0.5,
              minTrackingConfidence: 0.5,
            }
          )
      }

      if (!poseLandmarkerRef.current) {
        poseLandmarkerRef.current =
          await PoseLandmarker.createFromOptions(
            vision,
            {
              baseOptions: {
                modelAssetPath:
                  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
                delegate: 'CPU',
              },
              runningMode: 'VIDEO',
              numPoses: 1,
              minPoseDetectionConfidence: 0.5,
              minPosePresenceConfidence: 0.5,
              minTrackingConfidence: 0.5,
              outputSegmentationMasks: false,
            }
          )
      }

      const stream =
        await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: false,
        })

      streamRef.current = stream

      if (!videoRef.current) {
        stream.getTracks().forEach(
          (track) => track.stop()
        )

        streamRef.current = null

        throw new Error('Video element unavailable.')
      }

      videoRef.current.srcObject = stream

      await videoRef.current.play()

      lastVideoTimeRef.current = -1

      setCameraOn(true)

      animationRef.current =
        requestAnimationFrame(detectLandmarks)
    } catch (err) {
      console.error('Camera error:', err)

      stopCamera()

      setError(
        'Could not start camera or landmark detection. ' +
        'Check permissions and your internet connection.'
      )
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    return () => {
      if (animationRef.current !== null) {
        cancelAnimationFrame(animationRef.current)
      }

      if (recordingTimerRef.current !== null) {
        window.clearTimeout(recordingTimerRef.current)
      }

      requestRef.current?.abort()
      requestRef.current = null

      recorderRef.current?.cancel()

      streamRef.current?.getTracks().forEach(
        (track) => track.stop()
      )

      streamRef.current = null

      landmarkerRef.current?.close()
      poseLandmarkerRef.current?.close()

      landmarkerRef.current = null
      poseLandmarkerRef.current = null
    }
  }, [])

  const visiblePrediction =
    prediction?.target_sign === selectedSign.toLowerCase()
      ? prediction
      : null

  const visibleSummary =
    summary?.targetSign === selectedSign.toLowerCase()
      ? summary
      : null

  const recognizedCorrectly =
    visiblePrediction?.status === 'recognized' &&
    visiblePrediction.target_match === true

  const recognitionTitle = !visiblePrediction
    ? ''
    : visiblePrediction.status === 'recognized'
      ? recognizedCorrectly
        ? 'Target Sign Recognized!'
        : 'Different Sign Recognized'
      : visiblePrediction.status === 'uncertain'
        ? 'Uncertain Prediction'
        : visiblePrediction.status === 'insufficient_landmarks'
          ? 'Adjust Your Position'
          : 'Practice Result'

  return (
    <section className="webcam-section">
      <p className="eyebrow">02 / PRACTICE</p>
      <h2>Live practice studio</h2>

      <div className="practice-target">
        Practicing: <strong>{selectedSign}</strong>
      </div>

      <p>
        Record one complete sign and receive
        AI-powered recognition feedback.
      </p>

      <div className="camera-container">
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          style={{
            display: cameraOn ? 'block' : 'none',
          }}
        />

        <canvas
          ref={canvasRef}
          className="landmark-canvas"
          style={{
            display: cameraOn ? 'block' : 'none',
          }}
        />

        {!cameraOn && (
          <div className="camera-placeholder">
            Camera is off
          </div>
        )}

        {recording && (
          <div className="recording-indicator">
            <span className="recording-dot" />
            REC {duration.toFixed(1)}s
          </div>
        )}
      </div>

      <div className="practice-controls">
      <div className="camera-controls">
        {!cameraOn ? (
          <button
            onClick={startCamera}
            disabled={loading}
          >
            {loading
              ? 'Loading MediaPipe...'
              : 'Start Camera'}
          </button>
        ) : (
          <button
            onClick={stopCamera}
            disabled={recording || analyzing}
          >
            Stop Camera
          </button>
        )}
      </div>

      {cameraOn && (
        <>
          <div className="detection-status">
            <p>
              Hands detected:{' '}
              <strong>{handCount} / 2</strong>
            </p>

            <p>
              Upper body:{' '}
              <strong
                style={{
                  color: poseDetected
                    ? '#16a34a'
                    : '#dc2626',
                }}
              >
                {poseDetected
                  ? 'Detected'
                  : 'Not detected'}
              </strong>
            </p>

            <p>
              Elbows visible:{' '}
              <strong>{elbowCount} / 2</strong>
            </p>
          </div>

          {!poseDetected ? (
            <p className="position-guidance">
              Adjust your position so both shoulders
              are visible within the camera frame.
            </p>
          ) : (
            <p className="position-guidance good">
              Good positioning! Keep your signing
              hand or hands within the camera frame.
            </p>
          )}

          <div className="recording-panel">
            <h3>Record Your Sign</h3>

            {analyzing ? (
              <>
                <h3>Analyzing Your Sign...</h3>

                <p>
                  CueIn is processing your landmarks
                  and comparing your movement with
                  the trained recognition model.
                </p>

                <button
                  className="cancel-record-button"
                  onClick={cancelRecording}
                >
                  Cancel Analysis
                </button>
              </>
            ) : !recording ? (
              <>
                <p>
                  Start recording, perform {selectedSign}
                  {' '}once, and stop when finished.
                </p>

                <button
                  className="record-button"
                  onClick={startRecording}
                  disabled={!poseDetected}
                >
                  ● Start Recording
                </button>
              </>
            ) : (
              <>
                <p>
                  Recording: <strong>
                    {recordingTarget}
                  </strong>
                </p>

                <div className="recording-stats">
                  <div>
                    <strong>
                      {duration.toFixed(1)}s
                    </strong>
                    <span>Duration</span>
                  </div>

                  <div>
                    <strong>{frameCount}</strong>
                    <span>Frames captured</span>
                  </div>
                </div>

                <div className="recording-progress">
                  <div
                    style={{
                      width: `${Math.min(
                        duration / 10 * 100,
                        100
                      )}%`,
                    }}
                  />
                </div>

                <div className="recording-actions">
                  <button
                    className="stop-record-button"
                    onClick={() => void finishRecording()}
                  >
                    ■ Stop & Analyze Sign
                  </button>

                  <button
                    className="cancel-record-button"
                    onClick={cancelRecording}
                  >
                    Cancel
                  </button>
                </div>

                <p className="recording-note">
                  Recording stops automatically
                  after 10 seconds.
                </p>
              </>
            )}
          </div>
        </>
      )}

      </div>

      <div className="feedback-area">
      {!visiblePrediction && !visibleSummary && !analyzing && (
        <div className="feedback-empty" aria-live="polite">
          <strong>03 / AI recognition feedback</strong>
          <p>Record a sign to see your result here.</p>
        </div>
      )}
      {visiblePrediction && (
        <div
          aria-live="polite"
          className={`recording-result ${
            recognizedCorrectly
              ? 'result-success'
              : 'result-warning'
          }`}
        >
          <p className="eyebrow">
            AI RECOGNITION RESULT
          </p>

          <h3>{recognitionTitle}</h3>

          <p>{visiblePrediction.message}</p>

          <div className="recording-summary-grid">
            <div>
              <span>Selected sign</span>
              <strong>
                {visiblePrediction.target_sign}
              </strong>
            </div>

            <div>
              <span>Recognized sign</span>
              <strong>
                {visiblePrediction.status === 'recognized'
                  ? visiblePrediction.predicted_sign
                    ?? 'Unavailable'
                  : 'Not confirmed'}
              </strong>
            </div>

            <div>
              <span>Target match</span>
              <strong>
                {visiblePrediction.status !== 'recognized'
                  ? 'Not confirmed'
                  : visiblePrediction.target_match === true
                    ? 'Yes'
                    : visiblePrediction.target_match === false
                      ? 'No'
                      : 'Not confirmed'}
              </strong>
            </div>

            <div>
              <span>Model distance</span>
              <strong>
                {typeof visiblePrediction.distance === 'number'
                  ? visiblePrediction.distance.toFixed(4)
                  : 'Unavailable'}
              </strong>
            </div>
          </div>

          <p className="recording-note">
            Recognition model: KNN.
            Experimental recognition feedback.
            A matching prediction does not guarantee
            correct ASL technique.
          </p>
        </div>
      )}

      {visibleSummary && (
        <details open={!visibleSummary.valid}
          className={`recording-result ${
            visibleSummary.valid
              ? 'result-success'
              : 'result-warning'
          }`}
        >
          <summary>{visibleSummary.valid ? 'Recording details' : 'Please try again'}</summary>

          <p>{visibleSummary.message}</p>

          <div className="recording-summary-grid">
            <div>
              <span>Target sign</span>
              <strong>
                {visibleSummary.targetSign}
              </strong>
            </div>

            <div>
              <span>Frames captured</span>
              <strong>
                {visibleSummary.frameCount}
              </strong>
            </div>

            <div>
              <span>Features per frame</span>
              <strong>
                {visibleSummary.featureCount}
              </strong>
            </div>

            <div>
              <span>Duration</span>
              <strong>
                {visibleSummary.durationSeconds.toFixed(2)}s
              </strong>
            </div>

            <div>
              <span>Hand coverage</span>
              <strong>
                {visibleSummary.handCoverage.toFixed(1)}%
              </strong>
            </div>

            <div>
              <span>Shoulder coverage</span>
              <strong>
                {visibleSummary.shoulderCoverage.toFixed(1)}%
              </strong>
            </div>

            <div>
              <span>Camera resolution</span>
              <strong>
                {visibleSummary.width} × {visibleSummary.height}
              </strong>
            </div>

            <div>
              <span>Sequence dimensions</span>
              <strong>
                {visibleSummary.frameCount} × 158
              </strong>
            </div>
          </div>
        </details>
      )}
      </div>

      {error && (
        <p className="camera-error" role="alert">
          {error}
        </p>
      )}
    </section>
  )
}

export default WebcamPractice
