import { render, screen } from '@testing-library/react';
import App from './App';

test('renders movie recommender header', () => {
  render(<App />);
  const headerElements = screen.getAllByText(/Movie Recommender/i);
  expect(headerElements[0]).toBeInTheDocument();
});
