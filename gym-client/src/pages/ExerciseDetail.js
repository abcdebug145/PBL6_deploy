import PropTypes from 'prop-types';
import Timeline from '../components/Timeline';
import LiveRepCounter from '../components/LiveRepCounter';

export default function ExerciseDetail({
  exercise,
  onBack,
  file,
  onFileChange,
  onUpload,
  uploading,
  extracting,
  statusMessage,
  analysis,
  onJump,
  activeIssueIndex,
  processedVideoRef,
  liveTip,
}) {
  return (
    <main className="app-shell">
      <header className="exercise-header">
        <div className="header-left">
          <button className="back-home" onClick={onBack}>← Về trang chủ</button>
          <div className="header-info">
            <h2>{exercise.name}</h2>
            <p className="subtitle">{exercise.description}</p>
          </div>
        </div>

        <div className="header-upload">
          <label className="file-picker">
            <input
              type="file"
              accept="video/*"
              onChange={(event) => onFileChange(event.target.files?.[0] || null)}
            />
            Chọn video
          </label>
          {file && <span className="file-chip">{file.name}</span>}
          <button className="primary" onClick={onUpload} disabled={!file || uploading}>
            {uploading ? 'Đang tải...' : 'Upload'}
          </button>
        </div>
      </header>

      <section className="practice-grid">
        <article className="panel-block sample-panel">
          <h4>Video hướng dẫn</h4>
          <video
            key={exercise.name}
            className="tutorial-video"
            controls
            src={exercise.tutorialUrl}
          />
        </article>

        <article className="panel-block processed-panel">
          <div className="panel-heading">
            <h4>Video sau phân tích</h4>
          </div>

          <div className="processed-video-wrapper">
            {uploading && (
              <div className="loading-overlay">
                <div className="spinner" />
                <p>{extracting ? 'Đang trích xuất keypoints...' : 'AI đang phân tích...'}</p>
              </div>
            )}

            {analysis?.videoUrl ? (
              <div style={{ position: 'relative' }}>
                <video
                  ref={processedVideoRef}
                  className="processed-video"
                  controls
                  src={analysis.videoUrl}
                />
              </div>
            ) : (
              <div className="empty-state">
                <p>Hãy tải lên 1 video bài tập của bạn</p>
              </div>
            )}

            <div className="processed-footer">
              {analysis?.videoUrl ? (
                <>
                  <div className="footer-row footer-row--titles">
                    <div className="rep-panel">
                      <LiveRepCounter 
                        repLabels={analysis?.rep_labels || []}
                        videoRef={processedVideoRef}
                        fps={analysis?.fps || 30}
                        variant="inline"
                        mode="label"
                      />
                    </div>
                    <div className="tip-panel tip-title">Gợi ý chỉnh động tác</div>
                  </div>
                  <div className="footer-row footer-row--values">
                    <div className="rep-panel">
                      <LiveRepCounter 
                        repLabels={analysis?.rep_labels || []}
                        videoRef={processedVideoRef}
                        fps={analysis?.fps || 30}
                        variant="inline"
                        mode="value"
                      />
                    </div>
                    <div className={`tip-panel tip-content ${liveTip ? 'live-tip--active' : 'live-tip--idle'}`}>
                      <p>{liveTip ? liveTip.message : '\u00A0'}</p>
                    </div>
                  </div>
                </>
              ) : null}
            </div>
          </div>

        </article>

        <Timeline 
          entries={analysis?.issues || []} 
          onJump={onJump} 
          activeIndex={activeIssueIndex}
          errors={analysis?.errors}
          fps={analysis?.fps}
          repLabels={analysis?.error_rep_labels || []}
        />
      </section>

      {/* {statusMessage && <p className="status-text">{statusMessage}</p>} */}
    </main>
  );
}

ExerciseDetail.propTypes = {
  exercise: PropTypes.shape({
    name: PropTypes.string.isRequired,
    description: PropTypes.string.isRequired,
    tutorialUrl: PropTypes.string.isRequired,
  }).isRequired,
  onBack: PropTypes.func.isRequired,
  file: PropTypes.instanceOf(File),
  onFileChange: PropTypes.func.isRequired,
  onUpload: PropTypes.func.isRequired,
  uploading: PropTypes.bool,
  extracting: PropTypes.bool,
  statusMessage: PropTypes.string,
  analysis: PropTypes.shape({
    videoUrl: PropTypes.string,
    rep_labels: PropTypes.arrayOf(
      PropTypes.shape({
        rep_id: PropTypes.number,
        rep_number: PropTypes.number,
        label: PropTypes.string,
        confidence: PropTypes.number,
        time_start: PropTypes.number,
        time_end: PropTypes.number,
      })
    ),
    issues: PropTypes.arrayOf(
      PropTypes.shape({
        time: PropTypes.number.isRequired,
        description: PropTypes.string.isRequired,
      })
    ),
    errors: PropTypes.arrayOf(
      PropTypes.shape({
        frame: PropTypes.number,
        label: PropTypes.string,
        time: PropTypes.number,
      })
    ),
    fps: PropTypes.number,
    tips: PropTypes.arrayOf(
      PropTypes.shape({
        id: PropTypes.string,
        time: PropTypes.number,
        message: PropTypes.string,
      })
    ),
  }),
  onJump: PropTypes.func.isRequired,
  activeIssueIndex: PropTypes.number,
  processedVideoRef: PropTypes.shape({ current: PropTypes.instanceOf(Element) }),
  liveTip: PropTypes.shape({
    id: PropTypes.string,
    time_start: PropTypes.number,
    time_end: PropTypes.number,
    message: PropTypes.string,
    rep_id: PropTypes.number,
    rep_number: PropTypes.number,
  }),
};

ExerciseDetail.defaultProps = {
  file: null,
  uploading: false,
  extracting: false,
  statusMessage: '',
  analysis: null,
  activeIssueIndex: -1,
  processedVideoRef: null,
  liveTip: null,
};

