import { useMemo } from 'react';
import { useNavigate } from 'react-router-dom';
import ExerciseCard from '../components/ExerciseCard';
import { EXERCISES } from '../data/exercises';

export default function ExerciseList() {
  const navigate = useNavigate();
  const intro = useMemo(
    () => ({
      title: 'Chỉnh sửa tư thế tập luyện với AI',
      subtitle: 'Chọn bài tập bạn muốn luyện tập và tải video để được đánh giá.',
    }),
    []
  );

  const handleSelect = (exercise) => {
    navigate(`/exercise/${exercise.slug}`);
  };

  return (
    <main className="app-shell">
      <section className="hero">
        <p className="eyebrow">Gym posture coach</p>
        <h1>{intro.title}</h1>
        <p className="subtitle">{intro.subtitle}</p>
      </section>

      <section className="exercise-grid">
        {EXERCISES.map((exercise) => (
          <ExerciseCard key={exercise.name} exercise={exercise} onSelect={handleSelect} />
        ))}
      </section>
    </main>
  );
}

