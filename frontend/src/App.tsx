
import { useState } from 'react'
import WebcamPractice from './WebcamPractice'
import './App.css'

const signs = [
  'Hello',
  'Thank You',
  'Please',
  'Yes',
  'No',
]

function App() {
  const [selectedSign, setSelectedSign] = useState('Hello')

  return (
    <div className="app">
      <header className="navbar">
        <h2 className="logo">CueIn</h2>
        <span className="nav-label">ASL Learning & Practice Assistant</span>
      </header>

      <main>
        <section className="hero">
          <p className="eyebrow">WELCOME TO CUEIN</p>
          <h1>Learn ASL. Practice with confidence.</h1>
          <p className="subtitle">
            Explore beginner-friendly American Sign Language lessons
            and get ready to practice using your webcam.
          </p>
        </section>

        <section className="lesson-section">
          <h2>Choose a sign to learn</h2>
          <p>We'll begin with five common ASL signs.</p>

          <div className="sign-grid">
            {signs.map((sign) => (
              <button
                key={sign}
                className={`sign-card ${selectedSign === sign ? 'active' : ''}`}
                onClick={() => setSelectedSign(sign)}
              >
                <span className="sign-icon">✋</span>
                <span>{sign}</span>
              </button>
            ))}
          </div>
        </section>

        <section className="practice-section">
          <div>
            <p className="eyebrow">YOUR FIRST LESSON</p>
            <h2>{selectedSign}</h2>
            <p>
              You've selected "{selectedSign}". Next, we'll add
              an instructional video and live webcam practice.
            </p>
          </div>

          <div className="coming-soon">
            <span>▶</span>
            <p>Lesson video coming soon</p>
          </div>
        </section>
        <WebcamPractice />
      </main>

      <footer>
        CueIn • Capstone Project • Georgia State University
      </footer>
    </div>
  )
}

export default App
