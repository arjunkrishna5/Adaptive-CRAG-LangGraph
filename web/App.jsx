import React, { useEffect, useRef, useState } from 'react'
import {
  ArrowUp,
  ChevronDown,
  ChevronRight,
  FileText,
  Globe,
  Moon,
  Plus,
  RotateCcw,
  ShieldCheck,
  Sun,
  Upload,
} from 'lucide-react'

const STARTER_PROMPTS = [
  'What are the three failure modes of Naive RAG?',
  'How does Corrective RAG prevent hallucinations?',
  'What are the latest key features in Python 3.13?',
]

export default function App() {
  const [health, setHealth] = useState(null)
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [isAsking, setIsAsking] = useState(false)
  const [isUploading, setIsUploading] = useState(false)
  const [uploadError, setUploadError] = useState('')
  const [uploadedDoc, setUploadedDoc] = useState(null)
  const [openDrawers, setOpenDrawers] = useState({})
  const [theme, setTheme] = useState(() => localStorage.getItem('crag-theme') || 'light')

  const feedEndRef = useRef(null)

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    localStorage.setItem('crag-theme', theme)
  }, [theme])

  useEffect(() => {
    fetch('/api/health')
      .then((res) => res.json())
      .then((data) => setHealth(data))
      .catch(() => setHealth({ status: 'offline' }))
  }, [])

  useEffect(() => {
    feedEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, isAsking])

  function toggleDrawer(key) {
    setOpenDrawers((prev) => ({ ...prev, [key]: !prev[key] }))
  }

  async function handleFileUpload(event) {
    const file = event.target.files?.[0]
    if (!file) return

    setUploadError('')
    setIsUploading(true)
    const formData = new FormData()
    formData.append('file', file)

    try {
      const res = await fetch('/api/upload', { method: 'POST', body: formData })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Upload failed')
      setUploadedDoc(data)
    } catch (err) {
      setUploadError(err.message)
    } finally {
      setIsUploading(false)
      event.target.value = ''
    }
  }

  async function submitQuestion(rawQuestion) {
    const question = rawQuestion.trim()
    if (!question || isAsking) return

    setInput('')
    setMessages((prev) => [...prev, { role: 'user', content: question }])
    setIsAsking(true)

    try {
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question,
          chunks: uploadedDoc ? uploadedDoc.chunks : null,
          strict_verify: true,
        }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Request failed')

      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: data.answer,
          steps: data.steps || [],
          usedWebSearch: Boolean(data.used_web_search),
          groqCalls: data.groq_calls ?? 0,
          latencyMs: data.latency_ms ?? 0,
          sources: data.sources || [],
        },
      ])
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: `Error: ${err.message}`,
          isError: true,
        },
      ])
    } finally {
      setIsAsking(false)
    }
  }

  const searchLabel = health?.search_provider?.includes('Tavily')
    ? 'Tavily'
    : 'DuckDuckGo'

  const apiLabel = health?.groq_configured
    ? 'Groq'
    : health?.status === 'offline'
      ? 'Offline'
      : 'Unset'

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="sidebar-top">
          <div className="brand">
            <div>
              <div className="brand-name">Adaptive CRAG</div>
              <div className="brand-sub">Document & Web Assistant</div>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
              <button
                type="button"
                className="btn-text"
                onClick={() => setTheme((prev) => (prev === 'light' ? 'dark' : 'light'))}
                title={theme === 'light' ? 'Switch to dark mode' : 'Switch to light mode'}
                aria-label="Toggle color theme"
              >
                {theme === 'light' ? <Moon size={15} /> : <Sun size={15} />}
              </button>
              {messages.length > 0 && (
                <button
                  type="button"
                  className="btn-text"
                  onClick={() => {
                    setMessages([])
                    setOpenDrawers({})
                  }}
                  title="New chat"
                >
                  <Plus size={14} />
                  New
                </button>
              )}
            </div>
          </div>

          <div>
            <div className="section-label">Document</div>
            <label className="upload-box">
              <input
                type="file"
                accept=".pdf,.txt,.md,.csv,.json,.py"
                onChange={handleFileUpload}
                disabled={isUploading}
              />
              <Upload size={16} />
              <span>{isUploading ? 'Reading file...' : 'Upload PDF, TXT, or MD'}</span>
              <span className="hint">Max 10 MB</span>
            </label>

            {uploadError && <div className="error-banner">{uploadError}</div>}

            {uploadedDoc ? (
              <>
                <div className="doc-pill">
                  <div className="doc-pill-name">
                    <FileText size={14} />
                    <span title={uploadedDoc.filename}>{uploadedDoc.filename}</span>
                  </div>
                  <button
                    type="button"
                    className="btn-text"
                    onClick={() => setUploadedDoc(null)}
                    title="Reset to sample docs"
                  >
                    <RotateCcw size={13} />
                  </button>
                </div>
                <div className="doc-chunks">{uploadedDoc.num_chunks} indexed chunks</div>
              </>
            ) : (
              <div className="doc-chunks">
                Using built-in sample notes ({health?.default_chunks_count ?? 8} chunks)
              </div>
            )}
          </div>
        </div>

        <div className="sidebar-footer">
          <div className="meta-line">
            <span>API</span>
            <strong>{apiLabel}</strong>
          </div>
          <div className="meta-line">
            <span>Web Search</span>
            <strong>{searchLabel}</strong>
          </div>
        </div>
      </aside>

      <main className="main">
        <div className="chat-scroll">
          <div className="chat-container">
            {messages.length === 0 && (
              <div className="empty-state">
                <h1>
                  {uploadedDoc ? `Ask about ${uploadedDoc.filename}` : 'Ask your document anything'}
                </h1>
                <p>
                  {uploadedDoc
                    ? `${uploadedDoc.num_chunks} chunks ready. Ask anything inside your file, or ask an external question to trigger live web search.`
                    : 'Upload a PDF or text file on the left, or ask a question below. If your file doesn’t have the answer, it searches the web automatically.'}
                </p>
                {!uploadedDoc && (
                  <div className="starter-row">
                    {STARTER_PROMPTS.map((prompt) => (
                      <button
                        key={prompt}
                        type="button"
                        className="starter-chip"
                        disabled={isAsking}
                        onClick={() => submitQuestion(prompt)}
                      >
                        {prompt}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}

            {messages.map((msg, idx) => {
              if (msg.role === 'user') {
                return (
                  <div key={idx} className="msg-user-wrap">
                    <div className="msg-user">{msg.content}</div>
                  </div>
                )
              }

              const srcOpen = Boolean(openDrawers[`src-${idx}`])
              const traceOpen = Boolean(openDrawers[`trace-${idx}`])

              return (
                <div key={idx} className="msg-assistant">
                  <div className={`msg-answer ${msg.isError ? 'is-error' : ''}`}>
                    {msg.content}
                  </div>

                  {!msg.isError && (
                    <>
                      <div className="msg-footer">
                        <span className={`tag ${msg.usedWebSearch ? 'tag-web' : 'tag-local'}`}>
                          {msg.usedWebSearch ? <Globe size={12} /> : <ShieldCheck size={12} />}
                          {msg.usedWebSearch ? 'Web Search' : 'Document Grounded'}
                        </span>

                        {msg.sources?.length > 0 && (
                          <button
                            type="button"
                            className="drawer-toggle"
                            onClick={() => toggleDrawer(`src-${idx}`)}
                          >
                            {srcOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                            Sources ({msg.sources.length})
                          </button>
                        )}

                        {msg.steps?.length > 0 && (
                          <button
                            type="button"
                            className="drawer-toggle"
                            onClick={() => toggleDrawer(`trace-${idx}`)}
                          >
                            {traceOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                            Steps ({msg.steps.length}) · {msg.groqCalls} calls · {(msg.latencyMs / 1000).toFixed(1)}s
                          </button>
                        )}
                      </div>

                      {srcOpen && msg.sources?.length > 0 && (
                        <div className="sources-box">
                          {msg.sources.map((src, sIdx) => (
                            <div key={sIdx} className="source-entry">
                              <div className="source-name">{src.source}</div>
                              <p className="source-text">{src.content}</p>
                            </div>
                          ))}
                        </div>
                      )}

                      {traceOpen && msg.steps?.length > 0 && (
                        <div className="trace-list">
                          {msg.steps.map((step, stIdx) => (
                            <div key={stIdx}>
                              <strong>{step.label}</strong> — {step.detail}
                            </div>
                          ))}
                        </div>
                      )}
                    </>
                  )}
                </div>
              )
            })}

            {isAsking && <div className="thinking-line">Checking context and generating answer...</div>}
            <div ref={feedEndRef} />
          </div>
        </div>

        <div className="composer-wrap">
          <form
            className="composer"
            onSubmit={(e) => {
              e.preventDefault()
              submitQuestion(input)
            }}
          >
            <input
              type="text"
              placeholder={
                uploadedDoc
                  ? `Ask about ${uploadedDoc.filename}...`
                  : 'Ask a question...'
              }
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={isAsking}
            />
            <button
              type="submit"
              className="send-btn"
              disabled={isAsking || !input.trim()}
              aria-label="Send question"
            >
              <ArrowUp size={16} />
            </button>
          </form>
        </div>
      </main>
    </div>
  )
}
