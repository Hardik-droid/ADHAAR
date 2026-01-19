import React, { useState, useEffect } from 'react'
import axiosInstance from '../api'
import Header from './Header'
import AnalysisCards from './AnalysisCards'
import InclusionAnalysis from './InclusionAnalysis'
import MobilityAnalysis from './MobilityAnalysis'
import IdentityStressAnalysis from './IdentityStressAnalysis'
import AgeGroupAnomalies from './AgeGroupAnomalies'
import GhostChildAnalysis from './GhostChildAnalysis'
import IntegrityShieldAnalysis from './IntegrityShieldAnalysis'
import FinancialInclusionAnalysis from './FinancialInclusionAnalysis'
import UrbanGrowthAnalysis from './UrbanGrowthAnalysis'
import SpatialVisualization from './SpatialVisualization'
import TemporalVisualization from './TemporalVisualization'
import './Dashboard.css'

function Dashboard({ dataSummary }) {
  const [selectedState, setSelectedState] = useState(null)
  const [selectedDistrict, setSelectedDistrict] = useState(null)
  const [states, setStates] = useState([])
  const [districts, setDistricts] = useState([])
  const [statesLoading, setStatesLoading] = useState(true)
  const [districtsLoading, setDistrictsLoading] = useState(false)

  useEffect(() => {
    loadStates()
    const retryInterval = setInterval(() => {
      if (states.length === 0) loadStates()
      else clearInterval(retryInterval)
    }, 3000)
    return () => clearInterval(retryInterval)
  }, [states.length])

  useEffect(() => {
    if (selectedState) {
      loadDistricts(selectedState)
    } else {
      setDistricts([])
      setSelectedDistrict(null)
    }
  }, [selectedState])

  const loadStates = async () => {
    setStatesLoading(true)
    try {
      const { data } = await axiosInstance.get('/api/data/states', { timeout: 12000 })
      const list = Array.isArray(data?.states) ? data.states : []
      setStates(list)
    } catch (_) {
      setStates([])
    } finally {
      setStatesLoading(false)
    }
  }

  const loadDistricts = async (state) => {
    if (!state) { setDistricts([]); return }
    setDistrictsLoading(true)
    try {
      const { data } = await axiosInstance.get(`/api/data/districts?state=${encodeURIComponent(state)}`, { timeout: 10000 })
      const list = Array.isArray(data?.districts) ? data.districts : []
      setDistricts(list)
      // If current selected district is not in the new list, reset it.
      if (selectedDistrict && !list.includes(selectedDistrict)) {
        setSelectedDistrict(null)
      }
    } catch (_) {
      setDistricts([])
      setSelectedDistrict(null)
    } finally {
      setDistrictsLoading(false)
    }
  }

  return (
    <div className="dashboard">
      <Header 
        dataSummary={dataSummary}
        selectedState={selectedState}
        selectedDistrict={selectedDistrict}
        states={states}
        districts={districts}
        onStateChange={(s) => {
          // Reset district when state changes (prevents invalid district filter).
          setSelectedDistrict(null)
          setSelectedState(s)
        }}
        onDistrictChange={setSelectedDistrict}
        statesLoading={statesLoading}
        districtsLoading={districtsLoading}
      />
      
      <div className="dashboard-content">
        <AnalysisCards 
          selectedState={selectedState}
          selectedDistrict={selectedDistrict}
        />
        
        <div className="analysis-section">
          {selectedState && (
            <>
              <InclusionAnalysis 
                selectedState={selectedState}
                selectedDistrict={selectedDistrict}
              />
              <MobilityAnalysis 
                selectedState={selectedState}
                selectedDistrict={selectedDistrict}
              />
              <IdentityStressAnalysis 
                selectedState={selectedState}
                selectedDistrict={selectedDistrict}
              />
              <AgeGroupAnomalies 
                selectedState={selectedState}
                selectedDistrict={selectedDistrict}
              />
              <GhostChildAnalysis 
                selectedState={selectedState}
                selectedDistrict={selectedDistrict}
              />
              <IntegrityShieldAnalysis 
                selectedState={selectedState}
                selectedDistrict={selectedDistrict}
              />
              <FinancialInclusionAnalysis 
                selectedState={selectedState}
                selectedDistrict={selectedDistrict}
              />
              <UrbanGrowthAnalysis 
                selectedState={selectedState}
                selectedDistrict={selectedDistrict}
              />
            </>
          )}
          {!selectedState && (
            <div className="analysis-placeholder">
              <p>Select a state to view detailed analysis</p>
            </div>
          )}
        </div>

        <div className="visualization-section">
          <SpatialVisualization 
            selectedState={selectedState}
          />
          {selectedState && (
            <TemporalVisualization 
              selectedState={selectedState}
              selectedDistrict={selectedDistrict}
            />
          )}
        </div>
      </div>
    </div>
  )
}

export default Dashboard
