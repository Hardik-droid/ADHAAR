import React, { useState, useEffect } from 'react'
import axiosInstance from '../api'
import './AnalysisCards.css'

function AnalysisCards({ selectedState, selectedDistrict }) {
  const [inclusionData, setInclusionData] = useState(null)
  const [mobilityData, setMobilityData] = useState(null)
  const [stressData, setStressData] = useState(null)
  const [anomalyData, setAnomalyData] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    loadAnalysisData()
  }, [selectedState, selectedDistrict])

  const loadAnalysisData = async () => {
    setLoading(true)
    try {
      const params = new URLSearchParams()
      if (selectedState) params.append('state', selectedState)
      if (selectedDistrict) params.append('district', selectedDistrict)

      const [inclusionRes, mobilityRes, stressRes, anomalyRes] = await Promise.all([
        axiosInstance.get(`/api/analysis/inclusion?${params}`),
        axiosInstance.get(`/api/analysis/mobility?${params}`),
        axiosInstance.get(`/api/analysis/identity-stress?${params}`),
        axiosInstance.get(`/api/analysis/age-group-anomalies?${params}`).catch(() => ({data: {error: true}}))
      ])

      setInclusionData(inclusionRes.data)
      setMobilityData(mobilityRes.data)
      setStressData(stressRes.data)
      setAnomalyData(anomalyRes.data)
    } catch (err) {
      if (import.meta.env.DEV) {
        console.error('Failed to load analysis data:', err)
      }
      setInclusionData({ error: true })
      setMobilityData({ error: true })
      setStressData({ error: true })
      setAnomalyData({ error: true })
    } finally {
      setLoading(false)
    }
  }

  if (loading) {
    return (
      <div className="analysis-cards loading">
        <div className="card-skeleton"></div>
        <div className="card-skeleton"></div>
        <div className="card-skeleton"></div>
        <div className="card-skeleton"></div>
      </div>
    )
  }

  return (
    <div className="analysis-cards">
      <div className="analysis-card inclusion">
        <div className="card-icon">📊</div>
        <div className="card-content">
          <h3>Inclusion Patterns</h3>
          {inclusionData && !inclusionData.error ? (
            <>
              <div className="card-stat">
                <span className="stat-value">{inclusionData.low_inclusion_percentage?.toFixed(2) || 0}%</span>
                <span className="stat-label">Low Inclusion Areas</span>
              </div>
              <div className="card-detail">
                {inclusionData.low_inclusion_locations || 0} locations identified
              </div>
            </>
          ) : (
            <div className="card-error">Data unavailable</div>
          )}
        </div>
      </div>

      <div className="analysis-card mobility">
        <div className="card-icon">🚶</div>
        <div className="card-content">
          <h3>Mobility Patterns</h3>
          {mobilityData && !mobilityData.error ? (
            <>
              <div className="card-stat">
                <span className="stat-value">{mobilityData.high_mobility_locations || 0}</span>
                <span className="stat-label">High Mobility Areas</span>
              </div>
              <div className="card-detail">
                {mobilityData.total_locations || 0} locations analyzed
              </div>
            </>
          ) : (
            <div className="card-error">Data unavailable</div>
          )}
        </div>
      </div>

      <div className="analysis-card stress">
        <div className="card-icon">⚠️</div>
        <div className="card-content">
          <h3>Identity Stress</h3>
          {stressData && !stressData.error ? (
            <>
              <div className="card-stat">
                <span className="stat-value">{stressData.high_stress_percentage?.toFixed(2) || 0}%</span>
                <span className="stat-label">High Stress Areas</span>
              </div>
              <div className="card-detail">
                {stressData.high_stress_locations || 0} locations identified
              </div>
            </>
          ) : (
            <div className="card-error">Data unavailable</div>
          )}
        </div>
      </div>

      <div className="analysis-card anomaly">
        <div className="card-icon">🚨</div>
        <div className="card-content">
          <h3>Age Group Anomalies</h3>
          {anomalyData && !anomalyData.error ? (
            <>
              <div className="card-stat">
                <span className="stat-value">{anomalyData.total_anomalies || 0}</span>
                <span className="stat-label">Total Anomalies</span>
              </div>
              <div className="card-detail">
                {anomalyData.summary?.stale_data_count || 0} stale, {anomalyData.summary?.missing_data_count || 0} missing, {anomalyData.summary?.sudden_spike_count || 0} spikes
              </div>
            </>
          ) : (
            <div className="card-error">Data unavailable</div>
          )}
        </div>
      </div>
    </div>
  )
}

export default AnalysisCards
