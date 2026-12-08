#!usr/bin/perl -w
############################################################################
###输入两个二维数组，合并成一个，要求有相同的行数.先平铺再输入
############################################################################
package com_vector;
BEGIN{}
sub com
{
	my($vector1_inf,$vector2_inf)=@_;
	@vector1=@$vector1_inf;
	@vector2=@$vector2_inf;
	my $chain_len=scalar(@vector1);
	my $fea_num1=0;
	my $fea_num2=0;
	my @combination=();
	
	if($#{$vector1[0]}+1>0)                ####判断feature1的特征数目
	{
		$fea_num1=$#{$vector1[0]}+1;
	}
	else
	{
		$fea_num1=1;
	}
	if($#{$vector2[0]}+1>0)                ####判断feature2的特征数目
	{
		$fea_num2=$#{$vector2[0]}+1;
	}
	else
	{
		$fea_num2=1;
	}
	
	my $flag=0;
	my @raw=();
	my $i=0;
	my $j=0;
	my $k=0;
	for($i=0;$i<$chain_len;$i++)
	{
		@raw=();
		$flag=0;
		
		for($j=0;$j<$fea_num1;$j++)
		{
			$raw[$flag]=$vector1[$i][$j];
			$flag++;
		}
		for($j=0;$j<$fea_num2;$j++)
		{
			$raw[$flag]=$vector2[$i][$j];
			$flag++;
		}
		push @combination,[@raw];		
	}	
	
	return @combination;
}
return 1;
END{}