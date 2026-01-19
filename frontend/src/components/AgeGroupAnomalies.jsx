import React, { useState, useEffect } from 'react'
import axiosInstance from '../api'
import './AnalysisComponent.css'

function AgeGroupAnomalies({ selectedState, selectedDistrict }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    if (selectedState) {
      loadAnomalyData()
    } else {
      setData(null)
      setLoading(false)
    }
  }, [selectedState, selectedDistrict])

  const loadAnomalyData = async () => {
    setLoading(true)
    try {
      const params = new URLSearchParams()
      if (selectedState) params.append('state', selectedState)
      if (selectedDistrict) params.append('district', selectedDistrict)

      const response = await axiosInstance.get(`/api/analysis/age-group-anomalies?${params}`)
      setData(response.data)
    } catch (err) {
      if (import.meta.env.DEV) {
        console.error('Failed to load age group anomaly data:', err)
      }
      setData({ error: true, errorMessage: err.response?.data?.errorMessage || 'An unexpected error occurred.' })
    } finally {
      setLoading(false)
    }
  }

  const getAnomalyTypeLabel = (type) => {
    const labels = {
      'stale_age_data': 'Stale Data (Not Updated)',
      'missing_age_data': 'Missing Data',
      'sudden_spike': 'Sudden Spike (Unexpected Increase)',
      'unusual_distribution': 'Unusual Distribution'
    }
    return labels[type] || type
  }

  const getSeverityColor = (severity) => {
    const colors = {
      'high': '#ff4444',
      'medium': '#ff8800',
      'low': '#ffbb00'
    }
    return colors[severity] || '#666'
  }

  const formatPincode = (pincode) => {
    if (!pincode || pincode === 'UNK' || pincode === 'nan') return 'Pincode Unavailable'
    return pincode
  }

  if (!selectedState) {
    return (
      <div className="analysis-component placeholder">
        <p>Please select a state to view age group anomaly analysis</p>
      </div>
    )
  }

  if (loading) {
    return <div className="analysis-component loading">Loading age group anomaly analysis...</div>
  }

  if (data && data.error) {
    return (
      <div className="analysis-component error">
        Failed to load age group anomaly analysis data: {data.errorMessage || data.error}
      </div>
    )
  }

  if (!data || data.total_anomalies === 0) {
    return (
      <div className="analysis-component no-anomalies">
        <p>✅ No age group anomalies detected for the selected filters.</p>
      </div>
    )
  }

  const topAnomalies = data.top_anomalies || []

  return (
    <div className="analysis-component">
      <h2>Age Group Anomaly Detection</h2>
      <p className="analysis-description">
        Detects locations where age group data is not updated (2+ days), missing (zero values), sudden spikes (unexpected large increases), or shows unusual patterns (one group &gt;95%)
      </p>

      <div className="anomaly-summary">
        <div className="summary-card">
          <h3>Total Anomalies</h3>
          <div className="summary-value">{data.total_anomalies || 0}</div>
          <div className="summary-label">out of {data.total_locations_analyzed || 0} locations</div>
        </div>
        <div className="summary-card">
          <h3>Stale Data</h3>
          <div className="summary-value" style={{color: '#ff8800'}}>
            {data.summary?.stale_data_count || 0}
          </div>
          <div className="summary-label">Not updated for 2+ days</div>
        </div>
        <div className="summary-card">
          <h3>Missing Data</h3>
          <div className="summary-value" style={{color: '#ff4444'}}>
            {data.summary?.missing_data_count || 0}
          </div>
          <div className="summary-label">Zero age group values</div>
        </div>
        <div className="summary-card">
          <h3>Sudden Spikes</h3>
          <div className="summary-value" style={{color: '#ff1744'}}>
            {data.summary?.sudden_spike_count || 0}
          </div>
          <div className="summary-label">Unexpected increases</div>
        </div>
        <div className="summary-card">
          <h3>Unusual Patterns</h3>
          <div className="summary-value" style={{color: '#ffbb00'}}>
            {data.summary?.unusual_distribution_count || 0}
          </div>
          <div className="summary-label">Abnormal distributions</div>
        </div>
      </div>

      {data.anomaly_breakdown && Object.keys(data.anomaly_breakdown).length > 0 && (
        <div className="anomaly-breakdown">
          <h3>Anomaly Breakdown</h3>
          <div className="breakdown-list">
            {Object.entries(data.anomaly_breakdown).map(([type, count]) => (
              <div key={type} className="breakdown-item">
                <span className="breakdown-type">{getAnomalyTypeLabel(type)}</span>
                <span className="breakdown-count">{count}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {topAnomalies.length > 0 && (
        <div className="anomalies-list">
          <h3>Top Anomalies (Most Critical)</h3>
          <div className="anomalies-table">
            <table>
              <thead>
                <tr>
                  <th>State</th>
                  <th>District</th>
                  <th>Pincode</th>
                  <th>Date</th>
                  <th>Type</th>
                  <th>Age 0-5</th>
                  <th>Age 5-17</th>
                  <th>Age 18+</th>
                  <th>Days/Spike Ratio</th>
                  <th>Severity</th>
                </tr>
              </thead>
              <tbody>
                {topAnomalies.slice(0, 20).map((anomaly, idx) => (
                  <tr key={idx}>
                    <td>{anomaly.state || 'N/A'}</td>
                    <td>{anomaly.district || 'N/A'}</td>
                    <td>{formatPincode(anomaly.pincode)}</td>
                    <td>{anomaly.date ? new Date(anomaly.date).toLocaleDateString() : 'N/A'}</td>
                    <td>
                      <span className="anomaly-type-badge">
                        {getAnomalyTypeLabel(anomaly.anomaly_type)}
                      </span>
                    </td>
                    <td>{anomaly.age_0_5?.toFixed(0) || 0}</td>
                    <td>{anomaly.age_5_17?.toFixed(0) || 0}</td>
                    <td>{anomaly.age_18_greater?.toFixed(0) || 0}</td>
                    <td>
                      {anomaly.anomaly_type === 'sudden_spike' && anomaly.spike_ratio !== undefined
                        ? `${(anomaly.spike_ratio * 100).toFixed(0)}% increase`
                        : anomaly.days_since_update !== null && anomaly.days_since_update !== undefined
                        ? `${anomaly.days_since_update} days`
                        : 'N/A'}
                    </td>
                    <td>
                      <span 
                        className="severity-badge"
                        style={{backgroundColor: getSeverityColor(anomaly.severity)}}
                      >
                        {anomaly.severity || 'unknown'}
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
  )
}

export default AgeGroupAnomalies
