import unittest
from generate import select_ids
class Scope(unittest.TestCase):
 def setUp(self):
  self.m={'objects':[{'object_id':str(i),'split':s,'seen':True} for s,n in [('train',290),('val',55),('test',155)] for i in range(n)]}
 def test_val(self):self.assertEqual(len(select_ids(self.m,'val')),55)
 def test_train(self):self.assertEqual(len(select_ids(self.m,'train')),290)
 def test_test_rejected(self):
  with self.assertRaises(ValueError):select_ids(self.m,'test')
 def test_unseen_rejected(self):
  self.m['objects'][290]['seen']=False
  with self.assertRaises(ValueError):select_ids(self.m,'val')
if __name__=='__main__':unittest.main()
