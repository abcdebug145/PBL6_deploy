import PropTypes from 'prop-types';

export default function ExerciseCard({ exercise, onSelect }) {
  const cardStyle = {
    '--card-color': exercise.color || '#6bc5f8',
    '--card-gradient': exercise.gradient || 'linear-gradient(135deg, #6bc5f8 0%, #4b6bff 100%)',
  };

  return (
    <article className="exercise-card" style={cardStyle} onClick={() => onSelect(exercise)}>
      <div className="exercise-card-icon">{exercise.icon || '💪'}</div>
      <header>
        <h3>{exercise.name}</h3>
        <p>{exercise.description}</p>
      </header>
    </article>
  );
}

ExerciseCard.propTypes = {
  exercise: PropTypes.shape({
    name: PropTypes.string.isRequired,
    description: PropTypes.string.isRequired,
    icon: PropTypes.string,
    color: PropTypes.string,
    gradient: PropTypes.string,
  }).isRequired,
  onSelect: PropTypes.func.isRequired,
};

