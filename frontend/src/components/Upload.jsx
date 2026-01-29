import { useState } from 'react'
import axios from 'axios'

export default function Upload() {
  const [text, setText] = useState('')
  const [result, setResult] = useState(null)

  const analyze = async () => {
    const res = await axios.post('http://localhost:8000/analyze', { text })
    setResult(res.data)
  }

  return (
    <div>
      <textarea rows="8" cols="80" onChange={e => setText(e.target.value)} />
      <br />
      <button onClick={analyze}>Analyze</button>
      {result && <pre>{JSON.stringify(result, null, 2)}</pre>}
    </div>
  )
}
