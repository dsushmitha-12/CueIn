import { useState } from 'react'
import WebcamPractice from './WebcamPractice'
import './App.css'

const signs = ['Hello', 'Thank You', 'Please', 'Yes', 'No']
const colors = ['lavender', 'rose', 'mint', 'amber', 'sky']
const descriptions = ['Greetings', 'Gratitude', 'Courtesy', 'Affirmation', 'Response']

function App() {
  const [selectedSign, setSelectedSign] = useState('Hello')
  const [practiceBusy, setPracticeBusy] = useState(false)
  const lesson = signs.indexOf(selectedSign)

  return (
    <div className="app">
      <header className="navbar">
        <a className="brand" href="#top"><span className="brand-mark" aria-hidden="true">✋</span><span>Cue<span className="brand-accent">In</span></span></a>
        <span className="nav-label">ASL learning & practice assistant</span>
      </header>
      <main id="top">
        <section className="hero">
          <div>
            <p className="eyebrow">A NEW WAY TO CONNECT</p>
            <h1>Every sign starts a conversation.</h1>
            <p className="subtitle">Learn American Sign Language, practice at your own pace, and build confidence with feedback on your signs.</p>
            <div className="hero-tags"><span>5 beginner signs</span><span>Webcam practice</span></div>
          </div>
          <svg className="hero-art" viewBox="0 0 180 160" aria-hidden="true">
            <circle cx="90" cy="80" r="72" fill="#ffffff" opacity=".06"/>
            <circle cx="90" cy="80" r="61" fill="none" stroke="#a5b4fc" strokeDasharray="3 6"/>
            <g fill="none" stroke="#c4b5fd" strokeWidth="2.5" strokeLinejoin="round"><path d="M74 139 L50 103 L26 79 L35 70 L58 87 L48 39 L59 34 L71 79 L72 20 L84 20 L88 76 L99 30 L111 34 L103 82 L124 54 L136 62 L122 111 L101 139 Z"/><path d="M74 139 L58 87 L88 76 L103 82 L122 111 L101 139 M58 87 L103 82"/></g>
            {[[74,139],[58,87],[88,76],[103,82],[122,111],[101,139],[59,34],[84,20],[111,34],[136,62],[26,79]].map(([x,y],i)=><circle key={i} cx={x} cy={y} r="4" fill="#5eead4"/>)}
          </svg>
        </section>
        <section className="lesson-section">
          <div className="section-heading"><div><h2>Choose a sign to learn</h2><p>Build your everyday ASL vocabulary.</p></div><span className="module-label">01 / Foundations</span></div>
          <div className="sign-grid">
            {signs.map((sign, i) => (
              <button key={sign} className={`sign-card ${colors[i]} ${selectedSign === sign ? 'active' : ''}`} disabled={practiceBusy} aria-pressed={selectedSign === sign} onClick={() => setSelectedSign(sign)}>
                <span className="sign-number">0{i+1}</span><span className="sign-icon" aria-hidden="true">✋</span>
                <span className="sign-copy"><strong>{sign}</strong><small>{descriptions[i]}</small></span>
                <span className="selection-mark" aria-hidden="true">{selectedSign === sign ? '✓' : '›'}</span>
              </button>
            ))}
          </div>
        </section>
        <div className="studio-grid">
          <section className="practice-section">
            <p className="eyebrow">01 / LEARN</p>
            <h2>{selectedSign}</h2>
            <div className={`coming-soon ${colors[lesson]}`}><span aria-hidden="true">✋</span><strong>Lesson {lesson+1} · {selectedSign}</strong><p>Instructional video coming soon</p></div>
            <h3>How to practice</h3>
            <ol className="practice-steps"><li>Learn the sign from a reliable ASL demonstration.</li><li>Turn on your camera and keep your shoulders and signing hand visible.</li><li>Record one complete sign, then stop to analyze.</li></ol>
            <a className="resource-link" href="https://www.lifeprint.com/" target="_blank" rel="noreferrer">Explore ASL University ↗</a>
            <p className="lesson-note">Recognition feedback is experimental and does not certify correct ASL technique.</p>
          </section>
          <WebcamPractice selectedSign={selectedSign} onBusyChange={setPracticeBusy} />
        </div>
      </main>
      <footer><strong>CueIn</strong> · Georgia State University · Capstone Project</footer>
    </div>
  )
}
export default App