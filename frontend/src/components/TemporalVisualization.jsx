import React, { useState, useEffect } from 'react'
import axiosInstance from '../api'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'
import './VisualizationComponent.css'

function TemporalVisualization({ selectedState, selectedDistrict }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    if (selectedState) {
      loadTemporalData()
    } else {
      setData(null)
      setLoading(false)
    }
  }, [selectedState, selectedDistrict])

  const loadTemporalData = async () => {
    setLoading(true)
    try {
      const params = new URLSearchParams()
      if (selectedState) params.append('state', selectedState)
      if (selectedDistrict) params.append('district', selectedDistrict)

      const response = await axiosInstance.get(`/api/analysis/temporal?${params}`)
      setData(response.data || [])
    } catch (err) {
      if (import.meta.env.DEV) {
        console.error('Failed to load temporal data:', err)
      }
      setData([])
    } finally {
      setLoading(false)
    }
  }

  if (!selectedState) {
    return null
  }

  if (loading) {
    return (
      <div className="visualization-component loading">
        <h2>Temporal Analysis</h2>
        <p>Loading temporal data...</p>
      </div>
    )
  }

  if (!data || data.length === 0) {
    return (
      <div className="visualization-component">
        <h2>Temporal Analysis</h2>
        <p>No temporal data available</p>
      </div>
    )
  }

  // Sort by date
  const sortedData = [...data].sort((a, b) => new Date(a.date) - new Date(b.date))

  return (
    <div className="visualization-component">
      <h2>Temporal Analysis</h2>
      <p className="visualization-description">
        Trends over time for {selectedState}{selectedDistrict ? ` - ${selectedDistrict}` : ''}
      </p>
      <ResponsiveContainer width="100%" height={400}>
        <LineChart data={sortedData}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="date" />
          <YAxis />
          <Tooltip />
          <Legend />
          <Line type="monotone" dataKey="total_enrolments" stroke="#8884d8" name="Total Enrolments" />
          <Line type="monotone" dataKey="age_0_5" stroke="#82ca9d" name="Age 0-5" />
          <Line type="monotone" dataKey="age_5_17" stroke="#ffc658" name="Age 5-17" />
          <Line type="monotone" dataKey="age_18_greater" stroke="#ff7300" name="Age 18+" />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

export default TemporalVisualization
