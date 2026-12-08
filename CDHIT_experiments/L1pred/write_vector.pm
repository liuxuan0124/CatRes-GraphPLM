#!usr/bin/perl -w
############################################################################
###输入写入地址，特征矩阵。把特征矩阵写入地址指向的文件
############################################################################
package write_vector;
BEGIN{}

sub write_vector
{
	my($dir_out,@vector)=@_;
	my $chain_len=scalar(@vector);
	my $i=0;
	my $j=0;
	my $fea_num=0;
	
	if($#{$vector[0]}+1>0)                ####判断一行的特征数目
	{
		$fea_num=$#{$vector[0]}+1;
	}
	else
	{
		$fea_num=1;
	}
	
	open(OUT,">".$dir_out)||die "Can not open file: $dir_out in the write_vector.pm\n";
	
	if($fea_num==1)
	{
		for($i=0;$i<$chain_len;$i++)
		{
			$vector[$i]=~s/\n|\r//g;
			print OUT "$vector[$i]\n";
		}
	}
	else
	{
		for($i=0;$i<$chain_len;$i++)
		{
			for($j=0;$j<$fea_num;$j++)
			{
				printf(OUT  "%.4f ",$vector[$i][$j]);
			}
			print OUT "\n";
		}
	}
	close(OUT);
}
return 1;
END{}