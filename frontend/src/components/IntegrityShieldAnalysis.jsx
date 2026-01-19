import React, { useState, useEffect } from 'react'
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip, Legend } from 'recharts'
import axiosInstance from '../api'
import './AnalysisComponent.css'

const COLORS = ['#dc3545', '#ffc107', '#28a745', '#0088FE', '#8884d8', '#82ca9d', '#ffc658']

function IntegrityShieldAnalysis({ selectedState, selectedDistrict }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    if (selectedState) {
      loadData()
    }
  }, [selectedState, selectedDistrict])

  const loadData = async () => {
    setLoading(true)
    try {
      const params = new URLSearchParams()
      if (selectedState) params.append('state', selectedState)
      if (selectedDistrict) params.append('district', selectedDistrict)

      const response = await axiosInstance.get(`/api/analysis/integrity-shield?${params}`)
      setData(response.data)
    } catch (err) {
      setData({ 
        error: true, 
        errorMessage: err.response?.data?.error || 'Failed to load integrity data' 
      })
    } finally {
      setLoading(false)
    }
  }

  if (loading) return <div className="analysis-component loading">Loading Integrity Shield...</div>

  if (data && data.error) {
    return (
      <div className="analysis-component error">
        <h3>System Integrity Shield Error</h3>
        <p>{data.errorMessage || data.error}</p>
      </div>
    )
  }

  const anomalies = data?.anomalies || []

  // Adaptive Chart Data: District Comparison or Pattern Severity
  const chartData = selectedDistrict 
    ? anomalies.reduce((acc, curr) => {
        const label = curr.severity.toUpperCase() + ' RISK'
        const existing = acc.find(item => item.name === label)
        if (existing) existing.value += 1
        else acc.push({ name: label, value: 1 })
        return acc
      }, []).sort((a, b) => b.value - a.value)
    : anomalies.reduce((acc, curr) => {
        const label = curr.district || 'Unknown'
        const existing = acc.find(item => item.name === label)
        if (existing) existing.value += 1
        else acc.push({ name: label, value: 1 })
        return acc
      }, []).sort((a, b) => b.value - a.value).slice(0, 7)

  const chartTitle = selectedDistrict 
    ? `System Integrity Profile for ${selectedDistrict}`
    : `Regional Anomalies (by District)`

  const getCellColor = (name, index) => {
    if (selectedDistrict) {
      if (name.includes('HIGH')) return '#dc3545'
      if (name.includes('MEDIUM')) return '#ffc107'
      return '#28a745'
    }
    return COLORS[index % COLORS.length]
  }

  return (
    <div className="analysis-component">
      <h2>System Integrity Shield</h2>
      <p className="analysis-description">
        Monitors for unusual repetition patterns and suspicious update frequencies.
      </p>

      <div className="analysis-stats">
        <div className="stat-card">
          <h3>Total Evaluated</h3>
          <div className="stat-value">{data?.total_locations || 0}</div>
        </div>
        <div className="stat-card">
          <h3>Anomalies</h3>
          <div className="stat-value highlight">{data?.anomalies_detected || 0}</div>
        </div>
        <div className="stat-card">
          <h3>Integrity Gap</h3>
          <div className="stat-value highlight">{data?.anomaly_percentage?.toFixed(2) || 0}%</div>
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

        {anomalies.length > 0 && (
          <div className="locations-list">
            <h3>Suspicious Patterns</h3>
            <div className="locations-table">
              <table>
                <thead>
                  <tr>
                    <th>{selectedDistrict ? 'Pincode' : 'District'}</th>
                    <th>Repeat Rate</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {anomalies.slice(0, 10).map((item, idx) => (
                    <tr key={idx}>
                      <td>{selectedDistrict ? (item.pincode || 'N/A') : item.district}</td>
                      <td>{item.repetition_rate?.toFixed(1)}%</td>
                      <td>
                        <span className={`severity-badge ${item.severity}`}>
                          {item.severity.toUpperCase()}
                        </span>
                      </td>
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

export default IntegrityShieldAnalysis
