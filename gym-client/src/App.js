import { useEffect, useRef, useState } from 'react';
import { BrowserRouter, Navigate, Route, Routes, useNavigate, useParams } from 'react-router-dom';
import './App.css';
import ExerciseList from './pages/ExerciseList';
import ExerciseDetail from './pages/ExerciseDetail';
import { EXERCISES } from './data/exercises';

const API_URL = 'http://localhost:5001'; // Backend service hợp nhất

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<ExerciseList />} />
        <Route path="/exercise/:slug" element={<ExerciseDetailPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}

function ExerciseDetailPage() {
  const { slug } = useParams();
  const navigate = useNavigate();
  const exercise = EXERCISES.find((item) => item.slug === slug);
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [extracting, setExtracting] = useState(false);
  const [statusMessage, setStatusMessage] = useState('');
  const [analysis, setAnalysis] = useState(null);
  const [activeIssueIndex, setActiveIssueIndex] = useState(-1);
  const [liveTip, setLiveTip] = useState(null);
  const processedVideoRef = useRef(null);
  const generatedVideoUrlRef = useRef('');

  useEffect(() => {
    return () => {
      if (generatedVideoUrlRef.current) {
        URL.revokeObjectURL(generatedVideoUrlRef.current);
      }
      // Cleanup videoUrl từ analysis
      if (analysis?.videoUrl) {
        URL.revokeObjectURL(analysis.videoUrl);
      }
    };
  }, [analysis?.videoUrl]);

  const handleFileChange = (nextFile) => {
    setFile(nextFile);
    setStatusMessage('');
    setActiveIssueIndex(-1);
    setLiveTip(null);
  };

  const handleUpload = async () => {
    if (!file) return;

    setUploading(true);
    setExtracting(true);
    setStatusMessage('Đang trích xuất keypoints từ video...');
    setActiveIssueIndex(-1);

    try {
      // Gửi video 1 lần: backend trích keypoints + predict + annotate
      const formData = new FormData();
      formData.append('video', file);

      setStatusMessage('Đang gửi video lên backend...');
      const analyzeResponse = await fetch(
        `${API_URL}/api/analyze-video?exercise=${encodeURIComponent(exercise.name)}`,
        {
          method: 'POST',
          body: formData,
        }
      );

      if (!analyzeResponse.ok) {
        const errorData = await analyzeResponse.json().catch(() => ({ message: 'Backend lỗi' }));
        throw new Error(errorData.message || 'Backend lỗi');
      }

      const payload = await analyzeResponse.json();

      // Debug rep labels in console
      // eslint-disable-next-line no-console
      console.log('rep_labels (backend):', payload.rep_labels);
      // eslint-disable-next-line no-console
      console.log('num_reps (backend):', payload.num_reps);

      const fps = payload.fps || 30.0;
      const frameLabels = payload.frame_labels || [];
      
      // Lọc rep_labels để chỉ lấy rep lỗi cho timeline (nhưng giữ tất cả cho rep counter)
      const errorRepLabels = (payload.rep_labels || []).filter(rep => rep.label !== 'correct' && rep.label !== 'Correct');

      // Video annotate từ backend nếu có
      let finalAnnotatedVideoUrl = URL.createObjectURL(file);
      const annotatedVideo = payload.annotated_video;
      if (annotatedVideo && annotatedVideo.base64) {
        try {
          const contentType = annotatedVideo.content_type || 'video/mp4';
          const binaryString = atob(annotatedVideo.base64);
          const bytes = new Uint8Array(binaryString.length);
          for (let i = 0; i < binaryString.length; i++) {
            bytes[i] = binaryString.charCodeAt(i);
          }
          const blob = new Blob([bytes], { type: contentType });
          finalAnnotatedVideoUrl = URL.createObjectURL(blob);
          setStatusMessage('Hoàn tất! Video đã được annotate.');
        } catch (error) {
          console.error('Error decoding video base64:', error);
        }
      }
      
      setAnalysis({
        videoFile: file, // Video gốc để hiển thị
        videoUrl: finalAnnotatedVideoUrl, // URL video đã annotate với skeleton màu đỏ
        issues: formatIssues(payload.issues || payload.mistakes || []),
        errors: payload.errors || [],
        rep_labels: payload.rep_labels || [], // Tất cả rep (kể cả correct) để đếm real-time
        error_rep_labels: errorRepLabels, // Chỉ rep lỗi cho timeline
        frame_labels: frameLabels, // Frame-level labels
        fps,
        tips: buildErrorTipsFromReps(errorRepLabels), // Tạo tips từ error_rep_labels với time_start và time_end
      });
      setStatusMessage(buildStatusMessage(payload.errors));
    } catch (error) {
      setStatusMessage(error.message || 'Có lỗi xảy ra, vui lòng thử lại.');
    } finally {
      setUploading(false);
      setExtracting(false);
    }
  };

  const handleJumpTimeline = (time, indexFromTimeline) => {
    // Kiểm tra time hợp lệ (finite và >= 0)
    if (time === undefined || time === null || !isFinite(time) || time < 0) {
      console.warn('Invalid time value:', time);
      return;
    }

    if (Number.isInteger(indexFromTimeline)) {
      setActiveIssueIndex(indexFromTimeline);
    } else if (analysis?.issues) {
      const idx = analysis.issues.findIndex((issue) => issue.time === time);
      setActiveIssueIndex(idx);
    }

    if (processedVideoRef.current) {
      processedVideoRef.current.currentTime = time;
      processedVideoRef.current.pause();
    }
  };

  useEffect(() => {
    const videoElement = processedVideoRef.current;
    if (!videoElement) return undefined;

    const handleTimeUpdate = () => {
      if (!analysis?.tips?.length) {
        setLiveTip(null);
        return;
      }
      const current = videoElement.currentTime;
      // Tìm tip có currentTime nằm trong khoảng time_start và time_end của rep
      const activeTip = analysis.tips.find(
        (tip) => current >= tip.time_start && current <= tip.time_end
      ) || null;
      setLiveTip(activeTip);
    };

    if (!analysis?.tips?.length) {
      setLiveTip(null);
      return undefined;
    }

    videoElement.addEventListener('timeupdate', handleTimeUpdate);
    // Cập nhật khi video seek
    videoElement.addEventListener('seeked', handleTimeUpdate);
    // Cập nhật ngay khi video load
    if (videoElement.readyState >= 2) {
      handleTimeUpdate();
    } else {
      videoElement.addEventListener('loadedmetadata', handleTimeUpdate);
    }
    
    return () => {
      videoElement.removeEventListener('timeupdate', handleTimeUpdate);
      videoElement.removeEventListener('seeked', handleTimeUpdate);
      videoElement.removeEventListener('loadedmetadata', handleTimeUpdate);
    };
  }, [analysis?.tips, processedVideoRef]);

  const handleGoBack = () => navigate('/');

  if (!exercise) {
    return <Navigate to="/" replace />;
  }

  return (
    <ExerciseDetail
      exercise={exercise}
      onBack={handleGoBack}
      file={file}
      onFileChange={handleFileChange}
      onUpload={handleUpload}
      uploading={uploading}
      extracting={extracting}
      statusMessage={statusMessage}
      analysis={analysis}
      onJump={handleJumpTimeline}
      activeIssueIndex={activeIssueIndex}
      processedVideoRef={processedVideoRef}
      liveTip={liveTip}
    />
  );
}

function formatIssues(list) {
  if (!Array.isArray(list) || !list.length) return [];
  return list.map((item, index) => ({
    time: typeof item.time === 'number' ? item.time : index * 5,
    description: item.description || item.detail || 'Chưa xác định lỗi',
  }));
}

async function resolveAnnotatedVideo(annotatedVideo, generatedVideoUrlRef) {
  const releaseGeneratedUrl = () => {
    if (generatedVideoUrlRef.current) {
      URL.revokeObjectURL(generatedVideoUrlRef.current);
      generatedVideoUrlRef.current = '';
    }
  };

  if (!annotatedVideo) {
    releaseGeneratedUrl();
    return '';
  }

  if (annotatedVideo.url) {
    releaseGeneratedUrl();
    return annotatedVideo.url;
  }

  if (!annotatedVideo.base64) {
    releaseGeneratedUrl();
    return '';
  }

  const contentType = annotatedVideo.content_type || 'video/mp4';
  const dataUrl = `data:${contentType};base64,${annotatedVideo.base64}`;

  try {
    const response = await fetch(dataUrl);
    const blob = await response.blob();
    const objectUrl = URL.createObjectURL(blob);
    releaseGeneratedUrl();
    generatedVideoUrlRef.current = objectUrl;
    return objectUrl;
  } catch (error) {
    console.error('Không thể decode video base64', error);
    releaseGeneratedUrl();
    return '';
  }
}

function buildStatusMessage(errors) {
  if (!Array.isArray(errors) || !errors.length) {
    return 'Upload thành công! AI đã trả kết quả.';
  }

  return errors
    .map((error) => error?.message || error?.detail || String(error))
    .join('\n');
}

function buildErrorTips(errors, fps) {
  if (!Array.isArray(errors) || !errors.length) return [];

  return errors
    .map((error, index) => {
      const time =
        typeof error.time === 'number'
          ? error.time
          : typeof error.frame === 'number'
          ? error.frame / fps
          : null;
      const message = mapErrorLabelToTip(error.label);
      if (time === null || !message) return null;
      return {
        id: `${error.frame ?? index}-${error.label ?? 'tip'}`,
        time,
        message,
      };
    })
    .filter(Boolean);
}

function buildErrorTipsFromReps(errorRepLabels) {
  if (!Array.isArray(errorRepLabels) || !errorRepLabels.length) return [];

  return errorRepLabels
    .map((rep) => {
      const message = mapErrorLabelToTip(rep.label);
      if (!message || rep.time_start === undefined || rep.time_end === undefined) return null;
      return {
        id: `rep-${rep.rep_id}-${rep.label}`,
        time_start: rep.time_start,
        time_end: rep.time_end,
        message,
        rep_id: rep.rep_id,
        rep_number: rep.rep_number,
      };
    })
    .filter(Boolean);
}

function mapErrorLabelToTip(label) {
  if (!label) return '';
  const normalized = typeof label === 'string' ? label : String(label);
  if (normalized === 'arm') return 'Hãy cố định cánh tay trên.';
  if (normalized === 'back') return 'Cố giữ lưng thẳng.';
  if (normalized === 'HongCao') return 'Hãy hạ thấp mông xuống.';
  if (normalized === 'VongLung') return 'Hãy nâng mông lên hơn nữa';
  if (normalized === 'error_depth') return 'Hãy hạ mông xuống nữa.';
  if (normalized === 'error_back') return 'Hãy giữ lưng thẳng.';
  return '';
}

export default App;
