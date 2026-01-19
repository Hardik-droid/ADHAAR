import React, { useState, useEffect } from 'react'
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip, Legend } from 'recharts'
import axiosInstance from '../api'
import './AnalysisComponent.css'

const COLORS = ['#0088FE', '#00C49F', '#FFBB28', '#FF8042', '#8884d8', '#82ca9d', '#ffc658']

function UrbanGrowthAnalysis({ selectedState, selectedDistrict }) {
  const [data, setData] = useState(null)
  const [shiftData, setShiftData] = useState(null)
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

      const [growthRes, shiftRes] = await Promise.all([
        axiosInstance.get(`/api/analysis/urban-growth?${params}`),
        axiosInstance.get(`/api/analysis/population-shift?${params}`)
      ])
      
      setData(growthRes.data)
      setShiftData(shiftRes.data)
    } catch (err) {
      setData({ error: true, errorMessage: 'Failed to load urban growth data' })
    } finally {
      setLoading(false)
    }
  }

  if (loading) return <div className="analysis-component loading">Loading Urban Growth Analysis...</div>

  const signals = data?.signals || []
  const trends = shiftData?.trends || []

  // Adaptive Chart Data: District Comparison or Growth Intensity
  const chartData = selectedDistrict 
    ? signals.reduce((acc, curr) => {
        const label = curr.severity.toUpperCase() + ' GROWTH'
        const existing = acc.find(item => item.name === label)
        if (existing) existing.value += 1
        else acc.push({ name: label, value: 1 })
        return acc
      }, []).sort((a, b) => b.value - a.value)
    : signals.reduce((acc, curr) => {
        const label = curr.district || 'Unknown'
        const existing = acc.find(item => item.name === label)
        if (existing) existing.value += 1
        else acc.push({ name: label, value: 1 })
        return acc
      }, []).sort((a, b) => b.value - a.value).slice(0, 7)

  const chartTitle = selectedDistrict 
    ? `Growth Intensity for ${selectedDistrict}`
    : `Regional Growth (by District)`

  const getCellColor = (name, index) => {
    if (selectedDistrict) {
      if (name.includes('HIGH')) return '#007bff'
      if (name.includes('MEDIUM')) return '#6610f2'
      return '#6f42c1'
    }
    return COLORS[index % COLORS.length]
  }

  return (
    <div className="analysis-component">
      <h2>Urban Growth & Population Shift</h2>
      <p className="analysis-description">
        Identifies regions undergoing rapid socio-economic expansion and demographic shifts.
      </p>

      <div className="analysis-stats">
        <div className="stat-card">
          <h3>Growth Signals</h3>
          <div className="stat-value highlight">{data?.growth_signals || 0}</div>
        </div>
        <div className="stat-card">
          <h3>Demographic Shifts</h3>
          <div className="stat-value highlight">{shiftData?.shift_signals || 0}</div>
        </div>
        <div className="stat-card">
          <h3>Exp. Expansion</h3>
          <div className="stat-value highlight">{data?.growth_percentage?.toFixed(2) || 0}%</div>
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

        <div className="locations-list">
          {signals.length > 0 && (
            <>
              <h3>Rapid Growth Clusters (by Pincode)</h3>
              <div className="locations-table">
                <table>
                  <thead>
                    <tr>
                      <th>District</th>
                      <th>Pincode</th>
                      <th>Growth</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {signals.slice(0, 5).map((item, idx) => (
                      <tr key={idx}>
                        <td>{item.district || 'N/A'}</td>
                        <td>{item.pincode || 'N/A'}</td>
                        <td>+{item.growth_rate?.toFixed(1)}%</td>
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
            </>
          )}

          {trends.length > 0 && (
            <div style={{ marginTop: '20px' }}>
              <h3>Demographic Shifts (by Pincode)</h3>
              <div className="locations-table">
                <table>
                  <thead>
                    <tr>
                      <th>District</th>
                      <th>Pincode</th>
                      <th>Max Change</th>
                      <th>Severity</th>
                    </tr>
                  </thead>
                  <tbody>
                    {trends.slice(0, 5).map((item, idx) => (
                      <tr key={idx}>
                        <td>{item.district || 'N/A'}</td>
                        <td>{item.pincode || 'N/A'}</td>
                        <td>{item.max_proportion_change?.toFixed(1)}%</td>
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
    </div>
  )
}

export default UrbanGrowthAnalysis
