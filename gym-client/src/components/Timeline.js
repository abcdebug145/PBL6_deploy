import PropTypes from 'prop-types';

export default function Timeline({ entries, onJump, activeIndex, errors, fps = 30.0 }) {
  // Hàm tính toán time từ frame và fps
  const calculateTime = (frame) => {
    if (frame === undefined || frame === null || isNaN(frame)) return 0;
    return frame / fps;
  };

  // Hàm gom các lỗi liên tiếp cùng label
  const groupConsecutiveErrors = (errorList) => {
    if (!errorList || errorList.length === 0) return [];
    
    // Sắp xếp theo frame
    const sorted = [...errorList].sort((a, b) => {
      const frameA = a.frame !== undefined && a.frame !== null ? a.frame : (a.time !== undefined ? Math.round(a.time * fps) : 0);
      const frameB = b.frame !== undefined && b.frame !== null ? b.frame : (b.time !== undefined ? Math.round(b.time * fps) : 0);
      return frameA - frameB;
    });
    
    const grouped = [];
    let currentGroup = null;
    
    for (let i = 0; i < sorted.length; i++) {
      const error = sorted[i];
      // Lấy frame từ error, nếu không có thì tính từ time
      let frame = error.frame !== undefined && error.frame !== null ? error.frame : undefined;
      if (frame === undefined && error.time !== undefined && error.time !== null) {
        frame = Math.round(error.time * fps);
      }
      
      const label = normalizeLabel(error.label);
      
      // Tính toán time từ frame nếu chưa có
      const time = error.time !== undefined && error.time !== null ? error.time : calculateTime(frame);
      
      // Bỏ qua nếu không có frame hợp lệ
      if (frame === undefined || frame === null || isNaN(frame)) {
        continue;
      }
      
      if (currentGroup === null) {
        // Bắt đầu nhóm mới
        currentGroup = {
          label,
          startTime: time,
          endTime: time,
          startFrame: frame,
          endFrame: frame,
          key: `group-${frame !== undefined ? frame : time}-${label}`,
        };
      } else if (
        currentGroup.label === label &&
        frame !== undefined &&
        currentGroup.endFrame !== undefined &&
        frame === currentGroup.endFrame + 1
      ) {
        // Mở rộng nhóm hiện tại (frame liên tiếp và cùng label)
        currentGroup.endTime = time;
        currentGroup.endFrame = frame;
      } else {
        // Lưu nhóm hiện tại và bắt đầu nhóm mới
        grouped.push(currentGroup);
        currentGroup = {
          label,
          startTime: time,
          endTime: time,
          startFrame: frame,
          endFrame: frame,
          key: `group-${frame !== undefined ? frame : time}-${label}`,
        };
      }
    }
    
    // Thêm nhóm cuối cùng
    if (currentGroup !== null) {
      grouped.push(currentGroup);
    }
    
    return grouped;
  };

  // Ưu tiên hiển thị errors nếu có, và gom các lỗi liên tiếp
  let displayItems = [];
  if (errors && errors.length > 0) {
    // Bỏ qua nhãn correct (không hiển thị trên timeline)
    const filteredErrors = errors.filter((e) => {
      const raw = normalizeLabelRaw(e.label);
      return raw !== 'correct' && raw !== 'Correct';
    });

    const grouped = groupConsecutiveErrors(filteredErrors);
    // Nếu gom được thì dùng kết quả gom, nếu không thì chuyển đổi errors thành format hiển thị
    if (grouped.length > 0) {
      displayItems = grouped;
    } else {
      // Fallback: hiển thị errors trực tiếp nếu không gom được
      displayItems = filteredErrors
        .filter(error => error.frame !== undefined && error.frame !== null)
        .map((error, index) => ({
          label: normalizeLabel(error.label),
          startTime: calculateTime(error.frame),
          endTime: calculateTime(error.frame),
          startFrame: error.frame,
          endFrame: error.frame,
          key: `error-${error.frame}-${error.label || index}`,
        }));
    }
  } else {
    // Xử lý entries để đảm bảo description là string
    displayItems = entries.map((entry, index) => {
      let description = 'Lỗi';
      if (entry.description) {
        description = typeof entry.description === 'string' ? entry.description : String(entry.description);
      }
      return {
        ...entry,
        description,
        label: description,
      };
    });
  }

  if (!displayItems || displayItems.length === 0) {
    return null;
  }

  return (
    <div className="timeline">
      <h5>Các lỗi được phát hiện</h5>
      <ul>
        {displayItems.map((item, index) => {
          // Chỉ hiển thị thời gian bắt đầu
          const timeDisplay = formatTime(item.startTime || item.time || 0);
          const timeValue = item.startTime || item.time || 0;
          
          const labelText = item.label || normalizeLabel(item.description) || 'Lỗi';
          
          return (
            <li key={item.key || item.time || index} className={activeIndex === index ? 'active' : ''}>
              <button onClick={() => onJump(timeValue, index)}>
                <span className="tl-time">{timeDisplay}</span>
                <span className="tl-arrow">▶────────────────</span>
                <span className="tl-label">{labelText}</span>
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

Timeline.propTypes = {
  entries: PropTypes.arrayOf(
    PropTypes.shape({
      time: PropTypes.number.isRequired,
      description: PropTypes.string.isRequired,
    })
  ),
  onJump: PropTypes.func.isRequired,
  activeIndex: PropTypes.number,
  errors: PropTypes.arrayOf(
    PropTypes.shape({
      frame: PropTypes.number,
      label: PropTypes.string,
      time: PropTypes.number,
    })
  ),
  fps: PropTypes.number,
};

Timeline.defaultProps = {
  entries: [],
  activeIndex: -1,
  errors: null,
  fps: 30.0,
};

function formatTime(seconds) {
  if (!isFinite(seconds) || seconds < 0) {
    return '0:00';
  }

  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60)
    .toString()
    .padStart(2, '0');
  return `${mins}:${secs}`;
}

function normalizeLabel(label) {
  if (!label) return 'Lỗi';
  const value = typeof label === 'string' ? label : String(label);
  if (value === 'Correct') return 'Đúng'; // sẽ bị lọc, giữ cho đủ mapping
  switch (value) {
    // biceps curl
    case 'arm':
      return 'Lỗi tay';
    case 'back':
      return 'Lỗi lưng chưa thẳng';
    // push up
    case 'HongCao':
      return 'Lỗi hông cao';
    case 'VongLung':
      return 'Lỗi lưng võng';
    // squat
    case 'error_back':
      return 'Lỗi lưng cong';
    case 'error_depth':
      return 'Lỗi chưa đủ độ sâu';
    default:
      return value;
  }
}

function normalizeLabelRaw(label) {
  if (!label) return '';
  return typeof label === 'string' ? label : String(label);
}

