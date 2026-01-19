import React, { useState, useEffect } from 'react'
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip, Legend } from 'recharts'
import axiosInstance from '../api'
import './AnalysisComponent.css'

const COLORS = ['#28a745', '#ffc107', '#dc3545', '#0088FE', '#8884d8', '#82ca9d', '#ffc658']

function FinancialInclusionAnalysis({ selectedState, selectedDistrict }) {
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

      const response = await axiosInstance.get(`/api/analysis/financial-inclusion?${params}`)
      setData(response.data)
    } catch (err) {
      setData({ 
        error: true, 
        errorMessage: err.response?.data?.error || 'Failed to load inclusion scout data' 
      })
    } finally {
      setLoading(false)
    }
  }

  if (loading) return <div className="analysis-component loading">Loading Inclusion Scout...</div>

  if (data && data.error) {
    return (
      <div className="analysis-component error">
        <h3>Financial Inclusion Scout Error</h3>
        <p>{data.errorMessage || data.error}</p>
      </div>
    )
  }

  const regions = data?.regions || []

  // Adaptive Chart Data: District Comparison or Readiness Tiers
  const chartData = selectedDistrict 
    ? regions.reduce((acc, curr) => {
        const label = curr.readiness_level.toUpperCase() + ' Readiness'
        const existing = acc.find(item => item.name === label)
        if (existing) existing.value += 1
        else acc.push({ name: label, value: 1 })
        return acc
      }, []).sort((a, b) => b.value - a.value)
    : regions.reduce((acc, curr) => {
        const label = curr.district || 'Unknown'
        const existing = acc.find(item => item.name === label)
        if (existing) existing.value += 1
        else acc.push({ name: label, value: 1 })
        return acc
      }, []).sort((a, b) => b.value - a.value).slice(0, 7)

  const chartTitle = selectedDistrict 
    ? `Readiness Tiers for ${selectedDistrict}`
    : `Regional Readiness (by District)`

  const getCellColor = (name, index) => {
    if (selectedDistrict) {
      if (name.includes('HIGH')) return '#28a745'
      if (name.includes('MEDIUM')) return '#ffc107'
      return '#dc3545'
    }
    return COLORS[index % COLORS.length]
  }

  return (
    <div className="analysis-component">
      <h2>Financial Inclusion Scout</h2>
      <p className="analysis-description">
        Profiles regions by digital activity levels to determine adoption readiness.
      </p>

      <div className="analysis-stats">
        <div className="stat-card">
          <h3>Total Regions</h3>
          <div className="stat-value">{data?.total_regions || 0}</div>
        </div>
        <div className="stat-card">
          <h3>Adopted Regions</h3>
          <div className="stat-value highlight">{data?.ready_regions || 0}</div>
        </div>
        <div className="stat-card">
          <h3>Readiness Rate</h3>
          <div className="stat-value highlight">{data?.readiness_percentage?.toFixed(2) || 0}%</div>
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

        {regions.length > 0 && (
          <div className="locations-list">
            <h3>Top Readiness Areas</h3>
            <div className="locations-table">
              <table>
                <thead>
                  <tr>
                    <th>District</th>
                    <th>Pincode</th>
                    <th>Activity Rate</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {regions.slice(0, 10).map((item, idx) => (
                    <tr key={idx}>
                      <td>{item.district || 'N/A'}</td>
                      <td>{item.pincode || 'N/A'}</td>
                      <td>{item.update_rate?.toFixed(1)}%</td>
                      <td>
                        <span className={`severity-badge ${item.readiness_level === 'high' ? 'low' : (item.readiness_level === 'medium' ? 'medium' : 'high')}`} style={{ background: item.readiness_level === 'high' ? '#28a745' : '' }}>
                          {item.readiness_level.toUpperCase()}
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

export default FinancialInclusionAnalysis
