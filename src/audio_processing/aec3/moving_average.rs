/// Moving average over vectors with fixed length, the reference's
/// `MovingAverageSpectrum`. Until the window has filled, the output averages
/// over the inputs seen so far rather than the full window.
pub struct MovingAverage {
    num_elements: usize,
    memory: Vec<f32>,
    history_len: usize,
    mem_index: usize,
    /// Inputs held in `memory`, capped at `history_len`.
    number_updates: usize,
}

impl MovingAverage {
    pub fn new(num_elements: usize, window_length: usize) -> Self {
        assert!(
            num_elements > 0,
            "moving average requires at least one element"
        );
        assert!(
            window_length > 0,
            "moving average window length must be positive"
        );
        let history_len = window_length.saturating_sub(1);
        let memory = vec![0.0; num_elements * history_len];
        Self {
            num_elements,
            memory,
            history_len,
            mem_index: 0,
            number_updates: 0,
        }
    }

    pub fn average(&mut self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), self.num_elements);
        assert_eq!(output.len(), self.num_elements);

        output.copy_from_slice(input);
        if self.history_len > 0 {
            for chunk in self.memory.chunks_exact(self.num_elements) {
                for (dst, &value) in output.iter_mut().zip(chunk.iter()) {
                    *dst += value;
                }
            }
        }

        // Divide by the number of points used to compute the average.
        let scaling = 1.0 / (self.number_updates + 1) as f32;
        for value in output.iter_mut() {
            *value *= scaling;
        }

        if self.history_len > 0 {
            let start = self.mem_index * self.num_elements;
            let end = start + self.num_elements;
            self.memory[start..end].copy_from_slice(input);
            self.mem_index = (self.mem_index + 1) % self.history_len;
        }
        self.number_updates = (self.number_updates + 1).min(self.history_len);
    }
}

#[cfg(test)]
mod tests {
    use super::MovingAverage;

    #[test]
    fn pass_through_when_unit_window() {
        const NUM_ELEM: usize = 4;
        const MEM_LEN: usize = 1;
        let mut avg = MovingAverage::new(NUM_ELEM, MEM_LEN);
        let mut output = [0.0f32; NUM_ELEM];
        let data1 = [1.0f32, 2.0, 3.0, 4.0];
        let data2 = [5.0f32, 1.0, 9.0, 7.0];
        let data3 = [3.0f32, 3.0, 5.0, 6.0];
        let data4 = [8.0f32, 4.0, 2.0, 1.0];

        avg.average(&data1, &mut output);
        assert_eq!(output, data1);

        avg.average(&data2, &mut output);
        assert_eq!(output, data2);

        avg.average(&data3, &mut output);
        assert_eq!(output, data3);

        avg.average(&data4, &mut output);
        assert_eq!(output, data4);
    }

    // Port of MovingAverageSpectrum.Average: the first outputs average over the
    // inputs seen so far, not over the full window.
    #[test]
    fn average() {
        const NUM_ELEM: usize = 4;
        const MEM_LEN: usize = 3;
        const E: f32 = 1e-6;
        let mut ma = MovingAverage::new(NUM_ELEM, MEM_LEN);
        let data1 = [1.0f32, 2.0, 3.0, 4.0];
        let data2 = [5.0f32, 1.0, 9.0, 7.0];
        let data3 = [3.0f32, 3.0, 5.0, 6.0];
        let data4 = [8.0f32, 4.0, 2.0, 1.0];
        let mut output = [0.0f32; NUM_ELEM];

        ma.average(&data1, &mut output);
        for i in 0..NUM_ELEM {
            assert!((output[i] - data1[i] / 1.0).abs() <= E, "i={i}");
        }

        ma.average(&data2, &mut output);
        for i in 0..NUM_ELEM {
            assert!(
                (output[i] - (data1[i] + data2[i]) / 2.0).abs() <= E,
                "i={i}"
            );
        }

        ma.average(&data3, &mut output);
        for i in 0..NUM_ELEM {
            let expected = (data1[i] + data2[i] + data3[i]) / 3.0;
            assert!((output[i] - expected).abs() <= E, "i={i}");
        }

        ma.average(&data4, &mut output);
        for i in 0..NUM_ELEM {
            let expected = (data2[i] + data3[i] + data4[i]) / 3.0;
            assert!((output[i] - expected).abs() <= E, "i={i}");
        }
    }
}
