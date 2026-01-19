import React, { useState, useEffect } from 'react'
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip, Legend } from 'recharts'
import axiosInstance from '../api'
import './AnalysisComponent.css'

const COLORS = ['#FF4444', '#FFBB28', '#00C49F', '#0088FE', '#8884d8', '#82ca9d', '#ffc658']

function GhostChildAnalysis({ selectedState, selectedDistrict }) {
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

      const response = await axiosInstance.get(`/api/analysis/ghost-child-indicator?${params}`)
      setData(response.data)
    } catch (err) {
      setData({ 
        error: true, 
        errorMessage: err.response?.data?.error || 'Failed to load ghost child data' 
      })
    } finally {
      setLoading(false)
    }
  }

  if (loading) return <div className="analysis-component loading">Loading Ghost Child Indicator...</div>

  if (data && data.error) {
    return (
      <div className="analysis-component error">
        <h3>Ghost Child Indicator Error</h3>
        <p>{data.errorMessage || data.error}</p>
      </div>
    )
  }

  const indicators = data?.indicators || []

  // Adaptive Chart Data: District Comparison or Severity Breakdown
  const chartData = selectedDistrict 
    ? indicators.reduce((acc, curr) => {
        const label = curr.severity.toUpperCase()
        const existing = acc.find(item => item.name === label)
        if (existing) existing.value += 1
        else acc.push({ name: label, value: 1 })
        return acc
      }, []).sort((a, b) => b.value - a.value)
    : indicators.reduce((acc, curr) => {
        const label = curr.district || 'Unknown'
        const existing = acc.find(item => item.name === label)
        if (existing) existing.value += 1
        else acc.push({ name: label, value: 1 })
        return acc
      }, []).sort((a, b) => b.value - a.value).slice(0, 7)

  const chartTitle = selectedDistrict 
    ? `Gap Severity Profile for ${selectedDistrict}`
    : `Enrollment Gaps (by District)`

  const getCellColor = (name, index) => {
    if (selectedDistrict) {
      if (name === 'HIGH') return '#dc3545'
      if (name === 'MEDIUM') return '#ffc107'
      return '#28a745'
    }
    return COLORS[index % COLORS.length]
  }

  return (
    <div className="analysis-component">
      <h2>Ghost Child Indicator</h2>
      <p className="analysis-description">
        Analyzes the delta between registered births and initial identity enrollments.
      </p>

      <div className="analysis-stats">
        <div className="stat-card">
          <h3>Locations Profiled</h3>
          <div className="stat-value">{data?.total_locations || 0}</div>
        </div>
        <div className="stat-card">
          <h3>Gaps Identified</h3>
          <div className="stat-value highlight">{data?.ghost_children_count || 0}</div>
        </div>
        <div className="stat-card">
          <h3>Delta Rate</h3>
          <div className="stat-value highlight">{data?.gap_percentage?.toFixed(2) || 0}%</div>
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

        {indicators.length > 0 && (
          <div className="locations-list">
            <h3>Top Priority Areas</h3>
            <div className="locations-table">
              <table>
                <thead>
                  <tr>
                    <th>District</th>
                    <th>Pincode</th>
                    <th>Identity Gap</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {indicators.slice(0, 10).map((item, idx) => (
                    <tr key={idx}>
                      <td>{item.district || 'N/A'}</td>
                      <td>{item.pincode || 'N/A'}</td>
                      <td className="negative-value">{Math.round(item.enrollment_gap)}</td>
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

export default GhostChildAnalysis
