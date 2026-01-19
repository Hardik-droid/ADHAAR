import React from 'react'
import './Header.css'

function Header({ dataSummary, selectedState, selectedDistrict, states, districts, onStateChange, onDistrictChange, statesLoading, districtsLoading }) {
  const stateOptions = states && states.length > 0 ? states : []
  const districtOptions = districts && districts.length > 0 ? districts : []

  return (
    <div className="header">
      <div className="header-content">
        <h1>Aadhaar Data Analysis Dashboard</h1>
        <p className="subtitle">Spatio-Temporal ML Analysis for Inclusion, Mobility & Identity Stress Patterns</p>
        
        {dataSummary && (
          <div className="data-summary">
            <div className="summary-item">
              <span className="summary-label">Total Records:</span>
              <span className="summary-value">{dataSummary.combined?.rows?.toLocaleString() || 0}</span>
            </div>
            <div className="summary-item">
              <span className="summary-label">Biometric:</span>
              <span className="summary-value">{dataSummary.biometric?.rows?.toLocaleString() || 0}</span>
            </div>
            <div className="summary-item">
              <span className="summary-label">Demographic:</span>
              <span className="summary-value">{dataSummary.demographic?.rows?.toLocaleString() || 0}</span>
            </div>
            <div className="summary-item">
              <span className="summary-label">Enrolment:</span>
              <span className="summary-value">{dataSummary.enrolment?.rows?.toLocaleString() || 0}</span>
            </div>
          </div>
        )}

        <div className="filters">
          <div className="filter-group">
            <label htmlFor="state-select">State ({stateOptions.length} available):</label>
            <select
              id="state-select"
              value={selectedState || ''}
              onChange={(e) => onStateChange(e.target.value || null)}
              disabled={statesLoading}
            >
              <option value="">{statesLoading ? 'Loading states...' : 'Select State'}</option>
              {stateOptions.map((state) => (
                <option key={state} value={state}>
                  {state}
                </option>
              ))}
            </select>
          </div>

          <div className="filter-group">
            <label htmlFor="district-select">District:</label>
            <select
              id="district-select"
              value={selectedDistrict || ''}
              onChange={(e) => onDistrictChange(e.target.value || null)}
              disabled={!selectedState || districtsLoading || districtOptions.length === 0}
            >
              <option value="">
                {districtsLoading ? 'Loading districts...' : 'Select District'}
              </option>
              {districtOptions.map((district) => (
                <option key={district} value={district}>
                  {district}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>
    </div>
  )
}

export default Header
