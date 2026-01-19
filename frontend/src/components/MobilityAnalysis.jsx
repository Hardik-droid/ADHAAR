import React, { useState, useEffect } from 'react'
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip, Legend } from 'recharts'
import axiosInstance from '../api'
import './AnalysisComponent.css'

const COLORS = ['#8884d8', '#82ca9d', '#ffc658', '#ff8042', '#0088FE', '#00C49F', '#FFBB28']

function MobilityAnalysis({ selectedState, selectedDistrict }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    if (selectedState) {
      loadMobilityData()
    } else {
      setData(null)
      setLoading(false)
    }
  }, [selectedState, selectedDistrict])

  const loadMobilityData = async () => {
    setLoading(true)
    try {
      const params = new URLSearchParams()
      if (selectedState) params.append('state', selectedState)
      if (selectedDistrict) params.append('district', selectedDistrict)

      const response = await axiosInstance.get(`/api/analysis/mobility?${params}`)
      setData(response.data)
    } catch (err) {
      if (import.meta.env.DEV) {
        console.error('Failed to load mobility analysis:', err)
      }
      setData({
        error: err.response?.data?.error || true,
        errorMessage: err.response?.data?.error || 'Failed to load mobility analysis data'
      })
    } finally {
      setLoading(false)
    }
  }

  const formatLocation = (pattern) => {
    if (selectedDistrict) {
      const pin = pattern.pincode
      if (!pin || pin === 'UNK' || pin === 'nan') return 'Pincode Unavailable'
      return pin
    }
    return pattern.district || 'Unknown District'
  }

  if (!selectedState) {
    return (
      <div className="analysis-component placeholder">
        <p>Please select a state to view mobility analysis</p>
      </div>
    )
  }

  if (loading) {
    return <div className="analysis-component loading">Loading mobility analysis...</div>
  }

  if (data && data.error) {
    const errorMsg = typeof data.error === 'string' ? data.error : (data.errorMessage || 'Failed to load mobility analysis data')
    return (
      <div className="analysis-component error">
        <h3>Error Loading Mobility Analysis</h3>
        <p>{errorMsg}</p>
        {errorMsg.includes('not trained') && (
          <p className="error-hint">The ML models may still be training. Please wait and try again.</p>
        )}
      </div>
    )
  }

  if (!data) {
    return <div className="analysis-component">No data available</div>
  }

  const topPatterns = data.top_mobility_patterns || []

  // Adaptive Chart Data: District Comparison or Activity Intensity
  const chartData = selectedDistrict 
    ? topPatterns.reduce((acc, curr) => {
        const label = curr.pincode ? `Area ${curr.pincode}` : 'Unknown Area'
        const existing = acc.find(item => item.name === label)
        if (existing) existing.value += 1
        else acc.push({ name: label, value: 1 })
        return acc
      }, []).sort((a, b) => b.value - a.value).slice(0, 5)
    : topPatterns.reduce((acc, curr) => {
        const label = curr.district || 'Unknown'
        const existing = acc.find(item => item.name === label)
        if (existing) existing.value += 1
        else acc.push({ name: label, value: 1 })
        return acc
      }, []).sort((a, b) => b.value - a.value).slice(0, 7)

  const chartTitle = selectedDistrict 
    ? `Mobility Hotspots in ${selectedDistrict}`
    : `Mobility Concentration (by District)`

  return (
    <div className="analysis-component">
      <h2>Mobility Pattern Analysis</h2>
      <p className="analysis-description">
        Detects anomalous geographic movements and emerging spatial clusters.
      </p>

      <div className="analysis-stats">
        <div className="stat-card">
          <h3>Total Analyzed</h3>
          <div className="stat-value">{data.total_locations || 0}</div>
        </div>
        <div className="stat-card">
          <h3>Mobility Clusters</h3>
          <div className="stat-value highlight">{data.high_mobility_locations || 0}</div>
        </div>
      </div>

      <div className="analysis-content-grid">
        {chartData.length > 0 && (
          <div className="analysis-chart-container">
            <h3>{chartTitle}</h3>
            <div style={{ width: '100%', height: 300 }}>
              <ResponsiveContainer>
                <PieChart>
                  <Pie
                    data={chartData}
                    cx="50%"
                    cy="50%"
                    innerRadius={60}
                    outerRadius={90}
                    paddingAngle={5}
                    dataKey="value"
                    label={({ name, percent }) => `${(percent * 100).toFixed(0)}%`}
                  >
                    {chartData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip />
                  <Legend />
                </PieChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        {topPatterns.length > 0 && (
          <div className="locations-list">
            <h3>Movement Signals</h3>
            <div className="locations-table">
              <table>
                <thead>
                  <tr>
                    <th>{selectedDistrict ? 'Pincode' : 'District'}</th>
                    <th>Date</th>
                  </tr>
                </thead>
                <tbody>
                  {topPatterns.slice(0, 10).map((pattern, idx) => (
                    <tr key={idx}>
                      <td>{formatLocation(pattern)}</td>
                      <td>{pattern.date ? new Date(pattern.date).toLocaleDateString() : 'N/A'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

export default MobilityAnalysis
