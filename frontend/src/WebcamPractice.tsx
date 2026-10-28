
import { useEffect, useRef, useState } from 'react'

function WebcamPractice() {
  const videoRef = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const [cameraOn, setCameraOn] = useState(false)
  const [error, setError] = useState('')

  const startCamera = async () => {
    setError('')

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false,
      })

      streamRef.current = stream

      if (videoRef.current) {
        videoRef.current.srcObject = stream
      }

      setCameraOn(true)
    } catch {
      setError('Unable to access the camera. Check browser permissions.')
    }
  }

  const stopCamera = () => {
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null

    if (videoRef.current) {
      videoRef.current.srcObject = null
    }

    setCameraOn(false)
  }

  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach((track) => track.stop())
    }
  }, [])

  return (
    <section className="webcam-section">
      <h2>Practice with Your Webcam</h2>
      <p>Turn on your camera to begin practicing ASL signs.</p>

      <div className="camera-container">
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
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
          <button onClick={startCamera}>Start Camera</button>
        ) : (
          <button onClick={stopCamera}>Stop Camera</button>
        )}
      </div>

      {error && <p className="camera-error">{error}</p>}
    </section>
  )
}

export default WebcamPractice
