import React, { useState, useEffect, useRef } from 'react'
import axiosInstance from './api'
import Dashboard from './components/Dashboard'
import './App.css'

function App() {
  const [dataSummary, setDataSummary] = useState(null)
  const [backendOk, setBackendOk] = useState(null)
  const pollRef = useRef(null)

  const checkHealth = async () => {
    try {
      const res = await axiosInstance.get('/health', { timeout: 8000, _noRetry: true })
      if (res.data && res.data.server === 'running') {
        setBackendOk(true)
        try {
          const s = await axiosInstance.get('/api/data/summary', { _noRetry: true })
          setDataSummary(s.data)
        } catch (_) {}
        return
      }
    } catch (_) {}
    setBackendOk(false)
  }

  useEffect(() => {
    checkHealth()
    pollRef.current = setInterval(checkHealth, 12000)
    return () => {
      if (pollRef.current) clearInterval(pollRef.current)
    }
  }, [])

  useEffect(() => {
    if (backendOk === true && pollRef.current) {
      clearInterval(pollRef.current)
      pollRef.current = null
    }
  }, [backendOk])

  return (
    <>
      {backendOk === false && (
        <div className="app-banner">
          Backend not running. <button type="button" onClick={checkHealth}>Retry</button>
          {' — '}Run: <code>cd backend</code> then <code>python main.py</code>
        </div>
      )}
      <div className="app">
        <Dashboard dataSummary={dataSummary} />
      </div>
    </>
  )
}

export default App
