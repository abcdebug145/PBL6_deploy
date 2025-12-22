import { useEffect, useState } from 'react';
import PropTypes from 'prop-types';

/**
 * Component hiển thị rep counter theo thời gian thực
 * Rep counter tăng khi video đến frame_start của từng rep
 */
export default function LiveRepCounter({ repLabels = [], videoRef, fps = 30, variant = 'overlay', mode = 'full' }) {
  const [currentRepCount, setCurrentRepCount] = useState(0);

  useEffect(() => {
    if (!videoRef?.current || !repLabels || repLabels.length === 0) {
      setCurrentRepCount(0);
      return;
    }

    const video = videoRef.current;

    const handleTimeUpdate = () => {
      const currentTime = video.currentTime;
      
      // Đếm số rep đã bắt đầu (time_start <= currentTime)
      const startedReps = repLabels.filter(rep => {
        const repStartTime = rep.time_start || (rep.frame_start / fps);
        return repStartTime <= currentTime;
      });

      if (startedReps.length === 0) {
        setCurrentRepCount(0);
      } else {
        // Lấy rep_number lớn nhất đã bắt đầu (0-based)
        const latestRep = startedReps[startedReps.length - 1];
        const repNumber = Number.isFinite(latestRep.rep_number)
          ? latestRep.rep_number
          : startedReps.length - 1;
        setCurrentRepCount(repNumber);
      }
    };

    video.addEventListener('timeupdate', handleTimeUpdate);
    
    // Cập nhật ngay khi video seek
    video.addEventListener('seeked', handleTimeUpdate);
    
    // Cập nhật khi video load
    if (video.readyState >= 2) {
      handleTimeUpdate();
    } else {
      video.addEventListener('loadedmetadata', handleTimeUpdate);
    }

    return () => {
      video.removeEventListener('timeupdate', handleTimeUpdate);
      video.removeEventListener('seeked', handleTimeUpdate);
      video.removeEventListener('loadedmetadata', handleTimeUpdate);
    };
  }, [repLabels, videoRef, fps]);

  if (!repLabels || repLabels.length === 0) {
    return null;
  }

  const overlay = variant === 'overlay';
  const className = overlay ? 'rep-counter-overlay' : 'rep-counter-inline';
  const containerStyle = overlay
    ? {
        position: 'absolute',
        top: '10px',
        right: '10px',
        backgroundColor: 'rgba(0, 0, 0, 0.7)',
        color: '#4CAF50',
        padding: '8px 16px',
        borderRadius: '8px',
        fontSize: '18px',
        fontWeight: 'bold',
        zIndex: 10,
        display: 'flex',
        alignItems: 'center',
        gap: '8px',
      }
    : undefined;

  if (mode === 'label') {
    return (
      <div className={`${className} rep-inline-label-only`} style={containerStyle}>
        <span className="rep-label">Rep</span>
      </div>
    );
  }

  if (mode === 'value') {
    return (
      <div className={`${className} rep-inline-values-only`} style={containerStyle}>
        <span className="rep-current">{currentRepCount}</span>
      </div>
    );
  }

  return (
    <div className={className} style={containerStyle}>
      <div className="rep-line">
        <span className="rep-label">Rep</span>
        <span className="rep-current">{currentRepCount}</span>
      </div>
    </div>
  );
}

LiveRepCounter.propTypes = {
  repLabels: PropTypes.arrayOf(
    PropTypes.shape({
      rep_id: PropTypes.number,
      rep_number: PropTypes.number,
      label: PropTypes.string,
      time_start: PropTypes.number,
      frame_start: PropTypes.number,
    })
  ),
  videoRef: PropTypes.shape({
    current: PropTypes.instanceOf(Element),
  }),
  fps: PropTypes.number,
  variant: PropTypes.oneOf(['overlay', 'inline']),
  mode: PropTypes.oneOf(['full', 'label', 'value']),
};

LiveRepCounter.defaultProps = {
  repLabels: [],
  videoRef: null,
  fps: 30,
  variant: 'overlay',
  mode: 'full',
};

