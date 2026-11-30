export const API_URL = (import.meta.env.VITE_API_URL || '/api').replace(/\/$/, '');

const unreachable = 'PlantGuard could not reach its analysis service. Start the backend and try again.';
const failed = 'The analysis could not be completed. Try again.';

export async function submitPhoto(path, file, signal) {
  const body = new FormData();
  body.append('file', file);

  let response;
  try {
    response = await fetch(API_URL + path, { method: 'POST', body, signal });
  } catch (error) {
    if (error instanceof TypeError) throw new Error(unreachable);
    throw error;
  }

  let payload;
  try {
    payload = await response.json();
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new Error(response.ok ? failed : unreachable);
  }
  if (!response.ok) {
    throw new Error(typeof payload.detail === 'string' ? payload.detail : failed);
  }
  return payload;
}
