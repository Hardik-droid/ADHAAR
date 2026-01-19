import React, { useState, useEffect } from 'react'
import axiosInstance from '../api'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'
import './VisualizationComponent.css'

function SpatialVisualization({ selectedState }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    loadSpatialData()
  }, [selectedState])

  const loadSpatialData = async () => {
    setLoading(true)
    try {
      const params = new URLSearchParams()
      if (selectedState) params.append('state', selectedState)

      const response = await axiosInstance.get(`/api/analysis/spatial?${params}`)
      setData(response.data || [])
    } catch (err) {
      if (import.meta.env.DEV) {
        console.error('Failed to load spatial data:', err)
      }
      setData([])
    } finally {
      setLoading(false)
    }
  }

  if (loading) {
    return (
      <div className="visualization-component loading">
        <h2>Spatial Analysis</h2>
        <p>Loading spatial data...</p>
      </div>
    )
  }

  if (!data || data.length === 0) {
    return (
      <div className="visualization-component">
        <h2>Spatial Analysis</h2>
        <p>No spatial data available</p>
      </div>
    )
  }

  // Prepare chart data (limit to top 10 states)
  const chartData = data.slice(0, 10).map(item => ({
    state: item.state || 'Unknown',
    total_enrolments: item.total_enrolments || 0,
    age_0_5: item.age_0_5 || 0,
    age_5_17: item.age_5_17 || 0,
    age_18_greater: item.age_18_greater || 0
  }))

  return (
    <div className="visualization-component">
      <h2>Spatial Analysis</h2>
      <p className="visualization-description">
        Distribution of enrolments across {selectedState ? 'districts' : 'states'}
      </p>
      <ResponsiveContainer width="100%" height={400}>
        <BarChart data={chartData}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="state" angle={-45} textAnchor="end" height={100} />
          <YAxis />
          <Tooltip />
          <Legend />
          <Bar dataKey="age_0_5" fill="#8884d8" name="Age 0-5" />
          <Bar dataKey="age_5_17" fill="#82ca9d" name="Age 5-17" />
          <Bar dataKey="age_18_greater" fill="#ffc658" name="Age 18+" />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

export default SpatialVisualization
