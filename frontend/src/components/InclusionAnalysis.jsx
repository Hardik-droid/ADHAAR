import React, { useState, useEffect } from 'react'
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip, Legend } from 'recharts'
import axiosInstance from '../api'
import './AnalysisComponent.css'

const COLORS = ['#0088FE', '#00C49F', '#FFBB28', '#FF8042', '#8884d8', '#82ca9d', '#ffc658']

function InclusionAnalysis({ selectedState, selectedDistrict }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    if (selectedState) {
      loadInclusionData()
    } else {
      setData(null)
      setLoading(false)
    }
  }, [selectedState, selectedDistrict])

  const loadInclusionData = async () => {
    setLoading(true)
    try {
      const params = new URLSearchParams()
      if (selectedState) params.append('state', selectedState)
      if (selectedDistrict) params.append('district', selectedDistrict)

      const response = await axiosInstance.get(`/api/analysis/inclusion?${params}`)
      setData(response.data)
    } catch (err) {
      if (import.meta.env.DEV) {
        console.error('Failed to load inclusion analysis:', err)
      }
      setData({ error: true })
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
        <p>Please select a state to view inclusion analysis</p>
      </div>
    )
  }

  if (loading) {
    return <div className="analysis-component loading">Loading inclusion analysis...</div>
  }

  if (data && data.error) {
    const errorMsg = typeof data.error === 'string' ? data.error : 'Failed to load inclusion analysis data'
    return (
      <div className="analysis-component error">
        <h3>Error Loading Inclusion Analysis</h3>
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

  const topLocations = data.top_low_inclusion || []

  // Adaptive Chart Data: District Comparison or Risk Severity
  const chartData = selectedDistrict 
    ? topLocations.reduce((acc, curr) => {
        const score = Math.abs(curr.inclusion_score || 0)
        const label = score > 0.7 ? 'Critical Risk' : (score > 0.4 ? 'Elevated Risk' : 'Low Risk')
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
    ? `Inclusion Risk Profile for ${selectedDistrict}`
    : `Regional Comparison (Top Districts)`

  const getCellColor = (name, index) => {
    if (selectedDistrict) {
      if (name === 'Critical Risk') return '#dc3545'
      if (name === 'Elevated Risk') return '#ffc107'
      return '#28a745'
    }
    return COLORS[index % COLORS.length]
  }

  return (
    <div className="analysis-component">
      <h2>Inclusion Pattern Analysis</h2>
      <p className="analysis-description">
        Analyzes regional data to identify areas with systemic inclusion gaps.
      </p>

      <div className="analysis-stats">
        <div className="stat-card">
          <h3>Total Analyzed</h3>
          <div className="stat-value">{data.total_locations || 0}</div>
        </div>
        <div className="stat-card">
          <h3>Low Inclusion Areas</h3>
          <div className="stat-value highlight">{data.low_inclusion_locations || 0}</div>
        </div>
        <div className="stat-card">
          <h3>Inclusion Gap</h3>
          <div className="stat-value highlight">{data.low_inclusion_percentage?.toFixed(2) || 0}%</div>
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
            <h3>Top Focus Areas</h3>
            <div className="locations-table">
              <table>
                <thead>
                  <tr>
                    <th>{selectedDistrict ? 'Pincode' : 'District'}</th>
                    <th>Date</th>
                    <th>Score</th>
                  </tr>
                </thead>
                <tbody>
                  {topLocations.slice(0, 10).map((location, idx) => (
                    <tr key={idx}>
                      <td>{formatLocation(location)}</td>
                      <td>{location.date ? new Date(location.date).toLocaleDateString() : 'N/A'}</td>
                      <td className="negative-value">{location.inclusion_score?.toFixed(3) || 'N/A'}</td>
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

export default InclusionAnalysis
