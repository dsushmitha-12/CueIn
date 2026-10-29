
import { useEffect, useRef, useState } from 'react'
import {
  FilesetResolver,
  HandLandmarker,
  DrawingUtils,
} from '@mediapipe/tasks-vision'

function WebcamPractice() {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const landmarkerRef = useRef<HandLandmarker | null>(null)
  const animationRef = useRef<number | null>(null)

  const [cameraOn, setCameraOn] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [handCount, setHandCount] = useState(0)

  const stopCamera = () => {
    if (animationRef.current !== null) {
      cancelAnimationFrame(animationRef.current)
      animationRef.current = null
    }

    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null

    if (videoRef.current) {
      videoRef.current.srcObject = null
    }

    const canvas = canvasRef.current
    canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height)

    setCameraOn(false)
    setHandCount(0)
  }

  const detectHands = () => {
    const video = videoRef.current
    const canvas = canvasRef.current
    const landmarker = landmarkerRef.current

    if (!video || !canvas || !landmarker || !streamRef.current) {
      return
    }

    if (video.readyState >= 2 && video.videoWidth > 0) {
      if (
        canvas.width !== video.videoWidth ||
        canvas.height !== video.videoHeight
      ) {
        canvas.width = video.videoWidth
        canvas.height = video.videoHeight
      }

      const ctx = canvas.getContext('2d')

      if (ctx) {
        ctx.clearRect(0, 0, canvas.width, canvas.height)

        const results = landmarker.detectForVideo(
          video,
          performance.now()
        )

        const drawingUtils = new DrawingUtils(ctx)

        for (const landmarks of results.landmarks) {
          drawingUtils.drawConnectors(
            landmarks,
            HandLandmarker.HAND_CONNECTIONS,
            { color: '#00FF88', lineWidth: 3 }
          )

          drawingUtils.drawLandmarks(landmarks, {
            color: '#FF4444',
            radius: 4,
          })
        }

        setHandCount((previous) =>
          previous === results.landmarks.length
            ? previous
            : results.landmarks.length
        )
      }
    }

    animationRef.current = requestAnimationFrame(detectHands)
  }

  const startCamera = async () => {
    if (loading || streamRef.current) return

    setLoading(true)
    setError('')

    try {
      const vision = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.0/wasm'
      )

      if (!landmarkerRef.current) {
        landmarkerRef.current = await HandLandmarker.createFromOptions(
          vision,
          {
            baseOptions: {
              modelAssetPath:
                'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numHands: 2,
          }
        )
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false,
      })

      streamRef.current = stream

      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }

      setCameraOn(true)
      detectHands()
    } catch (err) {
      console.error('Camera or MediaPipe error:', err)
      stopCamera()
      setError('Could not start camera or hand detection. Check permissions and your internet connection.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    return () => {
      if (animationRef.current !== null) {
        cancelAnimationFrame(animationRef.current)
      }

      streamRef.current?.getTracks().forEach((track) => track.stop())
      landmarkerRef.current?.close()
    }
  }, [])

  return (
    <section className="webcam-section">
      <h2>Practice with Your Webcam</h2>
      <p>
        Turn on your camera and show your hands to see
        MediaPipe landmark detection.
      </p>

      <div className="camera-container">
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          style={{ display: cameraOn ? 'block' : 'none' }}
        />

        <canvas
          ref={canvasRef}
          className="landmark-canvas"
          style={{ display: cameraOn ? 'block' : 'none' }}
        />

        {!cameraOn && (
          <div className="camera-placeholder">
            Camera is off
          </div>
        )}
      </div>

      <div className="camera-controls">
        {!cameraOn ? (
          <button onClick={startCamera} disabled={loading}>
            {loading ? 'Loading MediaPipe...' : 'Start Camera'}
          </button>
        ) : (
          <button onClick={stopCamera}>Stop Camera</button>
        )}
      </div>

      {cameraOn && (
        <p>
          Hands detected: <strong>{handCount}</strong>
        </p>
      )}

      {error && <p className="camera-error">{error}</p>}
    </section>
  )
}

export default WebcamPractice
