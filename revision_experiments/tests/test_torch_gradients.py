import unittest

import torch

from meta_bounds.torch_gradients import (
    GradientSampleBuffer,
    concatenate_task_gradients,
    flatten_gradients,
)


class TorchGradientUtilitiesTest(unittest.TestCase):
    def test_flatten_preserves_parameter_order(self):
        gradients = [torch.tensor([[1.0, 2.0]]), torch.tensor([3.0])]
        flattened = flatten_gradients(gradients)
        self.assertTrue(torch.equal(flattened, torch.tensor([1.0, 2.0, 3.0])))

    def test_joint_inner_vector_concatenates_tasks(self):
        task_gradients = [
            [torch.tensor([1.0, 2.0]), torch.tensor([3.0])],
            [torch.tensor([4.0, 5.0]), torch.tensor([6.0])],
        ]
        joint = concatenate_task_gradients(task_gradients)
        self.assertTrue(
            torch.equal(joint, torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        )

    def test_buffer_keeps_draw_axis_separate(self):
        buffer = GradientSampleBuffer()
        for offset in (0.0, 1.0):
            buffer.add_inner_draw(
                [
                    [torch.tensor([offset, 1.0])],
                    [torch.tensor([2.0, 3.0 + offset])],
                ]
            )
            buffer.add_outer_draw([torch.tensor([offset, 4.0])])
        inner, outer = buffer.tensors()
        self.assertEqual(tuple(inner.shape), (2, 4))
        self.assertEqual(tuple(outer.shape), (2, 2))


if __name__ == "__main__":
    unittest.main()
