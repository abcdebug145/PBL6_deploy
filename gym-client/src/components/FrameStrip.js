import PropTypes from 'prop-types';

export default function FrameStrip({ frames }) {
  if (!frames.length) {
    return null;
  }

  return (
    <div className="frame-strip">
      <h5>Keypoint Frames</h5>
      <div className="frame-list">
        {frames.map((frame, index) => (
          <img key={frame + index} src={frame} alt={`frame-${index}`} loading="lazy" />
        ))}
      </div>
    </div>
  );
}

FrameStrip.propTypes = {
  frames: PropTypes.arrayOf(PropTypes.string),
};

FrameStrip.defaultProps = {
  frames: [],
};

