import React, { useState, useEffect } from 'react'
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip, Legend } from 'recharts'
import axiosInstance from '../api'
import './AnalysisComponent.css'

const COLORS = ['#FF8042', '#FFBB28', '#FF4444', '#8884d8', '#82ca9d', '#00C49F', '#0088FE']

function IdentityStressAnalysis({ selectedState, selectedDistrict }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    if (selectedState) {
      loadStressData()
    } else {
      setData(null)
      setLoading(false)
    }
  }, [selectedState, selectedDistrict])

  const loadStressData = async () => {
    setLoading(true)
    try {
      const params = new URLSearchParams()
      if (selectedState) params.append('state', selectedState)
      if (selectedDistrict) params.append('district', selectedDistrict)

      const response = await axiosInstance.get(`/api/analysis/identity-stress?${params}`)
      setData(response.data)
    } catch (err) {
      if (import.meta.env.DEV) {
        console.error('Failed to load identity stress analysis:', err)
      }
      setData({
        error: err.response?.data?.error || true,
        errorMessage: err.response?.data?.error || 'Failed to load identity stress analysis data'
      })
    } finally {
      setLoading(false)
    }
  }

  const formatLocation = (location) => {
    if (selectedDistrict) {
      const pin = location.pincode
      if (!pin || pin === 'UNK' || pin === 'nan') return 'Pincode Unavailable'
      return pin
    }
    return location.district || 'Unknown District'
  }

  if (!selectedState) {
    return (
      <div className="analysis-component placeholder">
        <p>Please select a state to view identity stress analysis</p>
      </div>
    )
  }

  if (loading) {
    return <div className="analysis-component loading">Loading identity stress analysis...</div>
  }

  if (data && data.error) {
    const errorMsg = typeof data.error === 'string' ? data.error : (data.errorMessage || 'Failed to load identity stress analysis data')
    return (
      <div className="analysis-component error">
        <h3>Error Loading Identity Stress Analysis</h3>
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

  const topLocations = data.top_stress_locations || []

  // Adaptive Chart Data: District Comparison or Stress Levels
  const chartData = selectedDistrict 
    ? topLocations.reduce((acc, curr) => {
        const score = Math.abs(curr.stress_score || 0)
        const label = score > 0.8 ? 'Extreme Stress' : (score > 0.5 ? 'High Stress' : 'Moderate Stress')
        const existing = acc.find(item => item.name === label)
        if (existing) existing.value += 1
        else acc.push({ name: label, value: 1 })
        return acc
      }, []).sort((a, b) => b.value - a.value)
    : topLocations.reduce((acc, curr) => {
        const label = curr.district || 'Unknown'
        const existing = acc.find(item => item.name === label)
        if (existing) existing.value += 1
        else acc.push({ name: label, value: 1 })
        return acc
      }, []).sort((a, b) => b.value - a.value).slice(0, 7)

  const chartTitle = selectedDistrict 
    ? `Stress Intensity for ${selectedDistrict}`
    : `Stress Distribution (by District)`

  const getCellColor = (name, index) => {
    if (selectedDistrict) {
      if (name === 'Extreme Stress') return '#d32f2f'
      if (name === 'High Stress') return '#ef5350'
      return '#ff9800'
    }
    return COLORS[index % COLORS.length]
  }

  return (
    <div className="analysis-component">
      <h2>Identity Stress Analysis</h2>
      <p className="analysis-description">
        Monitors pressure points in the identity system using machine learning models.
      </p>

      <div className="analysis-stats">
        <div className="stat-card">
          <h3>Total Analyzed</h3>
          <div className="stat-value">{data.total_locations || 0}</div>
        </div>
        <div className="stat-card">
          <h3>Stress Clusters</h3>
          <div className="stat-value highlight">{data.high_stress_locations || 0}</div>
        </div>
        <div className="stat-card">
          <h3>System Strain</h3>
          <div className="stat-value highlight">{data.high_stress_percentage?.toFixed(2) || 0}%</div>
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
                      <Cell key={`cell-${index}`} fill={getCellColor(entry.name, index)} />
                    ))}
                  </Pie>
                  <Tooltip />
                  <Legend />
                </PieChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        {topLocations.length > 0 && (
          <div className="locations-list">
            <h3>Critical Strain Points</h3>
            <div className="locations-table">
              <table>
                <thead>
                  <tr>
                    <th>{selectedDistrict ? 'Pincode' : 'District'}</th>
                    <th>Strain Score</th>
                  </tr>
                </thead>
                <tbody>
                  {topLocations.slice(0, 10).map((location, idx) => (
                    <tr key={idx}>
                      <td>{formatLocation(location)}</td>
                      <td className="negative-value">{location.stress_score?.toFixed(4) || 'N/A'}</td>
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

export default IdentityStressAnalysis
